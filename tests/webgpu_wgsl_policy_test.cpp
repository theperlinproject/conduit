#include "webgpu/wgsl_policy.hpp"
#include <cstdio>

int main() {
    using conduit::webgpu::wgsl_buffer_bindings_valid;
    if (wgsl_buffer_bindings_valid("var<uniform> push_0: vec4<f32>;")) return 1;
    if (wgsl_buffer_bindings_valid("@binding(0) var<storage,read> data: array<f32>;")) return 2;
    if (wgsl_buffer_bindings_valid("@group(0) @binding(0) var<push_constant> push: vec4<f32>;")) return 3;
    if (!wgsl_buffer_bindings_valid("@group(0)\n@binding(3)\nvar<uniform> p: vec4<f32>;")) return 4;
    if (!wgsl_buffer_bindings_valid("@binding(2) /*nested /*x*/ comment*/ @group(0) var<storage, read_write> p: array<f32>;")) return 5;
    if (wgsl_buffer_bindings_valid("@group(0) @binding(0) var<uniform> a: vec4<f32>; var<uniform> b: vec4<f32>;")) return 6;
    if (wgsl_buffer_bindings_valid("// @group(0) @binding(0)\nvar<uniform> p: vec4<f32>;")) return 7;
    if (!wgsl_buffer_bindings_valid("/* var<uniform> bad: f32; */ fn f() { var x: f32; }")) return 8;
    std::puts("webgpu_wgsl_policy_test OK");
}
