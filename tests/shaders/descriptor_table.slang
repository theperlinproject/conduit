[[vk::binding(0, 0)]] Texture2D<float4> materials[4] : register(t0, space0);
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> output : register(u8, space0);

[shader("compute")]
[numthreads(64, 1, 1)]
void csMain(uint3 id : SV_DispatchThreadID) {
    // Adjacent threads select different materials, including fallback slots.
    uint material = NonUniformResourceIndex(id.x & 3u);
    float4 c = materials[material].Load(int3(0, 0, 0));
    output[id.x] = uint(round(c.r * 255.0));
}
