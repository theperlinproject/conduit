# Retire polling and browser buffer correctness

`retire_queue` skips redundant scans when fence values are unchanged and no new
batch has arrived. The CPU benchmark simulates 12,000 outstanding batches and
5,000 unchanged polls; every callback must be released exactly once.

WebGL2 distinguishes element-array and other-data buffer objects at first bind.
The GLES WebAssembly implementation now validates the requested usage, initially
binds index buffers to ELEMENT_ARRAY_BUFFER (keeping VAO cache coherent), and
uses COPY targets for later transfers. The browser-only readback helper uses
WebGL getBufferSubData for explicit readbacks and bounded cross-class GPU copies;
regular CPU uploads use bufferSubData. Index/non-index buffers must be separate,
including application upload rings; update Perlin as well as Conduit. Native
GLES retains normal OpenGL ES behavior. Browser inline flush avoids deferred
CPU snapshot copying.

Run `tests/webgl_index_buffers.html` in a WebGL2-capable browser: it reproduces
the old invalid bind and cross-class copy, then exercises the corrected first
bind, same-class copies, CPU staging and repeated indexed rendering. It is an API
sequence test, not a compiled engine test. Headless Chromium GPU initialization
failed/timed out in this environment, so no browser pass is claimed. The C++
policy test checks all 128 usage combinations and 16,384 type pairs. The six
CPU/null tests passed. Native GPU and Emscripten builds remain unverified.
