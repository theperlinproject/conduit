#include "metal/metal_mailbox.hpp"

// Gate drawable availability without a window or a running display server.
@interface ControlledLayer : CAMetalLayer
@property(nonatomic, strong) dispatch_semaphore_t entered;
@property(nonatomic, strong) dispatch_semaphore_t releaseDrawable;
@property(nonatomic, strong) dispatch_semaphore_t presented;
@property(nonatomic, strong) id<MTLTexture> texture;
@property(nonatomic) CFTimeInterval presentedTime;
@property(nonatomic) BOOL presentedOnMainThread;
@end

@implementation ControlledLayer
- (void)present {
    self.presentedOnMainThread = [NSThread isMainThread];
    dispatch_semaphore_signal(self.presented);
}
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)handler {
    handler((id<MTLDrawable>)self);
}
- (id<CAMetalDrawable>)nextDrawable {
    dispatch_semaphore_signal(self.entered);
    dispatch_semaphore_wait(self.releaseDrawable, DISPATCH_TIME_FOREVER);
    return (id<CAMetalDrawable>)self;
}
@end

// Record both queues on one timeline without submitting to a display.
@interface RecordingQueue : NSObject
@property(nonatomic, copy) NSString* name;
@property(nonatomic, strong) NSMutableArray<NSString*>* operations;
@property(nonatomic, strong) id<MTLTexture> copied;
@property(nonatomic, strong) id<MTLEvent> event;
@property(nonatomic) BOOL failCommandBuffer;
@property(nonatomic) BOOL failBlit;
@property(nonatomic, copy) MTLCommandBufferHandler scheduled;
@property(nonatomic, copy) MTLCommandBufferHandler completed;
@end

@implementation RecordingQueue
- (id<MTLCommandBuffer>)commandBuffer {
    [self.operations addObject:[self.name stringByAppendingString:@" buffer"]];
    return self.failCommandBuffer ? nil : (id<MTLCommandBuffer>)self;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    [self.operations addObject:@"blit encoder"];
    return self.failBlit ? nil : (id<MTLBlitCommandEncoder>)self;
}
- (void)copyFromTexture:(id<MTLTexture>)source
            sourceSlice:(NSUInteger)slice
            sourceLevel:(NSUInteger)level
           sourceOrigin:(MTLOrigin)origin
             sourceSize:(MTLSize)size
              toTexture:(id<MTLTexture>)destination
       destinationSlice:(NSUInteger)dstSlice
       destinationLevel:(NSUInteger)dstLevel
      destinationOrigin:(MTLOrigin)dstOrigin {
    [self.operations addObject:@"blit copy"];
    self.copied = source;
}
- (void)endEncoding {
    [self.operations addObject:@"blit end"];
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self.operations addObject:[NSString stringWithFormat:@"signal %llu", (unsigned long long)value]];
    self.event = event;
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self.operations addObject:[NSString stringWithFormat:@"wait %llu", (unsigned long long)value]];
    self.event = event;
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)handler {
    self.scheduled = handler;
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)handler {
    self.completed = handler;
}
- (void)commit {
    [self.operations addObject:[self.name stringByAppendingString:@" commit"]];
}
@end

static int displayed = 0, skipped = 0;
static void record(bool shown) noexcept {
    ++(shown ? displayed : skipped);
}

int main() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device)
            return 77;
        auto* layer = [ControlledLayer layer];
        layer.device = device;
        layer.presented = dispatch_semaphore_create(0);
        layer.entered = dispatch_semaphore_create(0);
        layer.releaseDrawable = dispatch_semaphore_create(0);
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:layer.pixelFormat
                                                                        width:8
                                                                       height:8
                                                                    mipmapped:NO];
        layer.texture = [device newTextureWithDescriptor:desc];
        NSMutableArray<NSString*>* operations = [NSMutableArray array];
        auto* recorder = [RecordingQueue new];
        recorder.name = @"copy";
        recorder.operations = operations;
        auto* renderer = [RecordingQueue new];
        renderer.name = @"render";
        renderer.operations = operations;
        id<MTLCommandQueue> queue = (id<MTLCommandQueue>)renderer;
        id<MTLCommandBuffer> recordedCopy = (id<MTLCommandBuffer>)recorder;
        const auto checkOperations = [&](NSArray<NSString*>* expected) {
            const bool matched = [operations isEqualToArray:expected];
            if (!matched)
                NSLog(@"Expected operations %@, got %@", expected, operations);
            [operations removeAllObjects];
            return matched;
        };
        const auto checkCopy = [&](unsigned frame) {
            return checkOperations(@[
                       @"render buffer", @"copy buffer", [NSString stringWithFormat:@"wait %u", frame], @"blit encoder",
                       @"blit copy", @"blit end", [NSString stringWithFormat:@"signal %u", frame], @"render commit",
                       @"copy commit"
                   ]) &&
                   renderer.event && renderer.event == recorder.event && !renderer.copied && !renderer.scheduled;
        };
        const auto waiting = [&] {
            return dispatch_semaphore_wait(layer.entered, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0;
        };
        conduit::metal::drawable_mailbox mailbox((id<MTLCommandQueue>)recorder);
        mailbox.track((id<MTLDrawable>)layer, record);
        if (displayed != 0 || skipped != 1)
            return 6;
        layer.presentedTime = 1.0;
        if (mailbox.acquire(layer, queue, 8, 8, record))
            return 1;
        mailbox.submitted(layer);
        if (!waiting())
            return 2;
        auto first = mailbox.acquire(layer, queue, 8, 8, record);
        mailbox.submitted(layer);
        auto second = mailbox.acquire(layer, queue, 8, 8, record);
        mailbox.submitted(layer);
        auto third = mailbox.acquire(layer, queue, 8, 8, record);
        mailbox.submitted(layer);
        if (!first || !second || second == first || third != first)
            return 3;
        auto latest = mailbox.acquire(layer, queue, 8, 8, record);
        mailbox.submitted(layer);
        // No drawable has been released, so none of these frames should submit a marker.
        if (!checkOperations(@[]))
            return 10;
        dispatch_semaphore_signal(layer.releaseDrawable);
        if (!waiting() || latest != second || recorder.copied != latest)
            return 4;
        if (displayed != 1 || skipped != 1)
            return 7;
        // The only signal belongs to the newest frame, and the copy waits for it.
        if (!checkCopy(4))
            return 15;
        // Both the blit and direct paths must wait for Metal to schedule the
        // buffer before handing the drawable to the window server.
        const auto checkPresent = [&] {
            auto handler = recorder.scheduled;
            recorder.scheduled = nil;
            if (!handler || dispatch_semaphore_wait(layer.presented, DISPATCH_TIME_NOW) == 0)
                return false;
            handler(recordedCopy);
            return dispatch_semaphore_wait(layer.presented, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0 &&
                   !layer.presentedOnMainThread;
        };
        if (!checkPresent())
            return 8;
        mailbox.present(recordedCopy, (id<MTLDrawable>)layer);
        if (!checkPresent())
            return 9;
        // A target cannot be rendered to again until its copy has completed.
        auto finished = recorder.completed;
        recorder.completed = nil;
        auto fifth = mailbox.acquire(layer, queue, 8, 8, record);
        mailbox.submitted(layer);
        auto sixth = mailbox.acquire(layer, queue, 8, 8, record);
        if (fifth != first || !sixth || sixth == first || sixth == latest || !finished)
            return 11;
        finished(recordedCopy);
        mailbox.submitted(layer);
        dispatch_semaphore_signal(layer.releaseDrawable);
        if (!waiting() || recorder.copied != sixth || !checkCopy(6))
            return 12;
        // With nothing pending, the drawable is kept for the next frame.
        dispatch_semaphore_signal(layer.releaseDrawable);
        [NSThread sleepForTimeInterval:0.02];
        auto seventh = mailbox.acquire(layer, queue, 8, 8, record);
        if (seventh != first && seventh != latest)
            return 13;
        mailbox.submitted(layer);
        if (!waiting() || recorder.copied != seventh || !checkCopy(7))
            return 14;

        // A failure preparing either buffer or its encoder must not commit an
        // unpaired wait or register presentation of a drawable that cannot be copied.
        recorder.scheduled = nil;
        recorder.completed = nil;
        const auto submitAndRelease = [&]() -> id<MTLTexture> {
            auto texture = mailbox.acquire(layer, queue, 8, 8, record);
            if (!texture)
                return nil;
            mailbox.submitted(layer);
            dispatch_semaphore_signal(layer.releaseDrawable);
            return waiting() ? texture : nil;
        };
        const auto shown = displayed;
        renderer.failCommandBuffer = YES;
        auto failedSource = submitAndRelease();
        if (!failedSource || !checkOperations(@[ @"render buffer" ]))
            return 16;
        renderer.failCommandBuffer = NO;
        recorder.failCommandBuffer = YES;
        if (submitAndRelease() != failedSource || !checkOperations(@[ @"render buffer", @"copy buffer" ]))
            return 17;
        recorder.failCommandBuffer = NO;
        recorder.failBlit = YES;
        if (submitAndRelease() != failedSource ||
            !checkOperations(@[ @"render buffer", @"copy buffer", @"wait 10", @"blit encoder" ]) ||
            recorder.scheduled || recorder.completed || displayed != shown || skipped != 1)
            return 18;
        recorder.failBlit = NO;
        if (submitAndRelease() != failedSource || recorder.copied != failedSource || !checkCopy(11) ||
            displayed != shown + 1 || skipped != 1)
            return 19;
        recorder.scheduled = nil;
        recorder.completed = nil;
        // A mode change or resize must detach the blocked worker immediately.
        mailbox.reset();
        dispatch_semaphore_signal(layer.releaseDrawable);
        if (mailbox.acquire(layer, queue, 16, 16, record))
            return 5;
    }
    return 0;
}
