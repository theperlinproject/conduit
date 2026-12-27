#pragma once

#include <conduit/types.hpp>

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <dispatch/dispatch.h>

#include <memory>
#include <mutex>

namespace conduit::metal {
    // One outstanding nextDrawable per layer generation. Frames render offscreen and the
    // latest one is copied into each drawable as it becomes available, never a backlog.
    //
    // A drawable can still be on the display when it is handed out, and GPU work that
    // touches it then waits for the next refresh. Copies have their own queue so that this
    // wait cannot hold back the renderer's later frames.
    class drawable_mailbox {
        struct state_t {
            std::mutex mutex;
            dispatch_queue_t presenter = dispatch_queue_create("conduit.metal.present", DISPATCH_QUEUE_SERIAL);
            presentation_callback callback = nullptr;
            id<MTLCommandQueue> renderer = nil;
            id<MTLCommandQueue> copies = nil;
            // Each selected frame signals its number on the renderer's queue.
            id<MTLEvent> rendered = nil;
            uint64_t frame = 0;
            id<CAMetalDrawable> ready = nil;
            id<MTLTexture> pending = nil;
            uint64_t pending_frame = 0;
            NSMutableArray<id<MTLTexture>>* spares = [NSMutableArray array];
            bool fetching = false;
            bool cancelled = false;
        };

        std::shared_ptr<state_t> state;
        id<MTLCommandQueue> copies = nil;
        id<MTLTexture> rendering = nil;

        static void fetch(std::shared_ptr<state_t> slot, CAMetalLayer* layer) {
            // Capture the layer, never the swapchain or its device wrapper.
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
              for (;;) {
                  @autoreleasepool {
                      id<CAMetalDrawable> drawable = [layer nextDrawable];
                      std::lock_guard lock(slot->mutex);
                      if (slot->cancelled)
                          return;
                      if (!drawable || !slot->pending) {
                          slot->ready = drawable;
                          slot->fetching = false;
                          return;
                      }
                      if (!copy(slot, slot->pending, slot->pending_frame, drawable))
                          [slot->spares addObject:slot->pending];
                      slot->pending = nil;
                  }
              }
            });
        }

        // presentDrawable: can stall Metal submission on the window server. Keep
        // the same scheduling point, but serialize presents off the GPU queue.
        // The layer's drawable pool bounds the number of outstanding presents.
        static void schedule(std::shared_ptr<state_t> slot, id<MTLCommandBuffer> cb, id<MTLDrawable> drawable) {
            [cb addScheduledHandler:^(id<MTLCommandBuffer>) {
              dispatch_async(slot->presenter, ^{
                {
                    std::lock_guard lock(slot->mutex);
                    if (slot->cancelled)
                        return;
                }
                [drawable present];
              });
            }];
        }

        // Call with the slot locked. The source is reused once the copy has read it.
        static bool copy(const std::shared_ptr<state_t>& slot, id<MTLTexture> source, uint64_t frame,
                         id<CAMetalDrawable> drawable) {
            id<MTLTexture> target = drawable.texture;
            if (source.width != target.width || source.height != target.height ||
                source.pixelFormat != target.pixelFormat)
                return false;

            // The frame is already committed to the renderer. The slot lock keeps its
            // source out of the spare pool until the copy takes ownership.
            id<MTLCommandBuffer> done = [slot->renderer commandBuffer];
            if (!done)
                return false;
            id<MTLCommandBuffer> cb = [slot->copies commandBuffer];
            if (!cb)
                return false;
            [cb encodeWaitForEvent:slot->rendered value:frame];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (!blit)
                return false;
            const MTLOrigin origin = MTLOriginMake(0, 0, 0);
            [blit copyFromTexture:source
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:origin
                       sourceSize:MTLSizeMake(source.width, source.height, 1)
                        toTexture:target
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:origin];
            [blit endEncoding];
            std::shared_ptr<state_t> owner = slot;
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
              std::lock_guard lock(owner->mutex);
              if (!owner->cancelled)
                  [owner->spares addObject:source];
            }];
            track(drawable, slot->callback);
            schedule(slot, cb, drawable);

            [done encodeSignalEvent:slot->rendered value:frame];
            [done commit];
            [cb commit];
            return true;
        }

    public:
        // Tests pass their own queue to observe the copies.
        explicit drawable_mailbox(id<MTLCommandQueue> copies = nil) : copies(copies) {}

        void present(id<MTLCommandBuffer> cb, id<MTLDrawable> drawable) {
            if (state)
                schedule(state, cb, drawable);
            else
                [cb presentDrawable:drawable];
        }

        static void track(id<MTLDrawable> drawable, presentation_callback callback) {
            if (!callback)
                return;
            if (@available(macOS 10.15.4, *)) {
                [drawable addPresentedHandler:^(id<MTLDrawable> frame) { callback(frame.presentedTime > 0); }];
            }
        }

        ~drawable_mailbox() { reset(); }

        void reset() {
            if (state) {
                std::lock_guard lock(state->mutex);
                state->cancelled = true;
            }
            state.reset();
            rendering = nil;
        }

        // Returns the offscreen target for the next frame. Without one, the caller waits for
        // `drawable` itself: on the first frame, and after a timed-out acquisition so that a
        // hidden window cannot cause a spin.
        id<MTLTexture> acquire(CAMetalLayer* layer, id<MTLCommandQueue> renderer, NSUInteger width, NSUInteger height,
                               presentation_callback callback) {
            if (!state) {
                state = std::make_shared<state_t>();
                state->callback = callback;
                state->renderer = renderer;
                state->copies = copies ? copies : [layer.device newCommandQueue];
                state->rendered = [layer.device newEvent];
                if (!state->renderer || !state->copies || !state->rendered) {
                    reset();
                    return nil;
                }
            }
            {
                std::lock_guard lock(state->mutex);
                if (!state->fetching && !state->ready) {
                    if (state->pending)
                        [state->spares addObject:state->pending];
                    state->pending = nil;
                    return nil;
                }
                rendering = state->spares.lastObject;
                if (rendering)
                    [state->spares removeLastObject];
            }
            if (!rendering) {
                auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:layer.pixelFormat
                                                                                width:width
                                                                               height:height
                                                                            mipmapped:NO];
                desc.storageMode = MTLStorageModePrivate;
                desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                rendering = [layer.device newTextureWithDescriptor:desc];
                if (!rendering)
                    reset();
            }
            return rendering;
        }

        // Call after the frame is committed to the renderer's queue.
        void submitted(CAMetalLayer* layer) {
            if (!state)
                return;
            std::lock_guard lock(state->mutex);
            if (rendering) {
                const uint64_t frame = ++state->frame;
                if (state->ready) {
                    if (!copy(state, rendering, frame, state->ready))
                        [state->spares addObject:rendering];
                    state->ready = nil;
                } else {
                    // The skipped frame's target is only ever written on the renderer's queue, in order.
                    if (state->pending)
                        [state->spares addObject:state->pending];
                    state->pending = rendering;
                    state->pending_frame = frame;
                }
                rendering = nil;
            }
            if (!state->fetching) {
                state->fetching = true;
                fetch(state, layer);
            }
        }
    };
}
