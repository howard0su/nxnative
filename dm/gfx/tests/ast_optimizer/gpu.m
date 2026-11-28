// Run the ordinary-IR fixture and compare every data/guard word in both modes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>
#include "../../nvn/dmsh_abi.h"

static int graphics(id<MTLDevice> device, NSString *directory, BOOL zeroDepth, BOOL negativeClipDistance) {
    NSError *error = nil;
    MTLRenderPipelineDescriptor *pipelineDesc = [MTLRenderPipelineDescriptor new];
    for (NSString *stage in @[@"vs", @"ps"]) {
        NSString *file = [NSString stringWithFormat:@"direct_%@.metallib", stage];
        NSURL *url = [NSURL fileURLWithPath:[directory stringByAppendingPathComponent:file]];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        if (!library) { fprintf(stderr, "%s\n", error.description.UTF8String); return 2; }
        NSString *entry = zeroDepth && [stage isEqualToString:@"vs"] ? @"main0_z" : @"main0";
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (function.functionConstantsDictionary.count)
            function = [library newFunctionWithName:entry constantValues:[MTLFunctionConstantValues new] error:&error];
        if (!function) { fprintf(stderr, "%s\n", error ? error.localizedDescription.UTF8String : "missing Metal function"); return 2; }
        if ([stage isEqualToString:@"vs"]) pipelineDesc.vertexFunction = function;
        else pipelineDesc.fragmentFunction = function;
    }
    MTLVertexDescriptor *vertex = [MTLVertexDescriptor vertexDescriptor];
    vertex.attributes[0].format = MTLVertexFormatFloat4;
    vertex.layouts[0].stride = 4 * sizeof(float);
    pipelineDesc.vertexDescriptor = vertex;
    pipelineDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pipelineDesc error:&error];
    if (!pipeline) { fprintf(stderr, "%s\n", error.description.UTF8String); return 2; }
    MTLTextureDescriptor *targetDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:1 height:1 mipmapped:NO];
    targetDesc.usage = MTLTextureUsageRenderTarget;
    targetDesc.storageMode = MTLStorageModeShared;
    id<MTLTexture> target = [device newTextureWithDescriptor:targetDesc];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLRenderCommandEncoder> encoder = [command renderCommandEncoderWithDescriptor:pass];
    const float positions[3][4] = {{-1, -1, -.5f, 1}, {3, -1, -.5f, 1}, {-1, 3, -.5f, 1}};
    const uint32_t blend[2] = {0, 0};
    [encoder setRenderPipelineState:pipeline];
    [encoder setVertexBytes:positions length:sizeof positions atIndex:0];
    [encoder setFragmentBytes:blend length:sizeof blend atIndex:DMSH_BLEND_BUFFER];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1
               baseInstance:negativeClipDistance ? 5 : 4];
    [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
    if (command.error) { fprintf(stderr, "%s\n", command.error.description.UTF8String); return 2; }
    uint8_t rgba[4];
    [target getBytes:rgba bytesPerRow:sizeof rgba fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
    printf("direct graphics RGBA: %u %u %u %u\n", rgba[0], rgba[1], rgba[2], rgba[3]);
    if (zeroDepth || negativeClipDistance) return rgba[0] != 0 || rgba[1] != 0 || rgba[2] != 0 || rgba[3] != 0;
    return rgba[0] != 56 || rgba[1] != 255 || rgba[2] != 128 || rgba[3] != 255;
}

int main(int argc, const char **argv) { @autoreleasepool {
    if (argc != 2 && !(argc == 3 && strcmp(argv[2], "graphics") == 0)) return 2;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return 77;
    if (argc == 3) return graphics(device, @(argv[1]), NO, NO) || graphics(device, @(argv[1]), NO, YES) ||
                          graphics(device, @(argv[1]), YES, NO);
    id<MTLCommandQueue> queue = [device newCommandQueue];
    enum { GUARD = 16, WORDS = 64 };
    uint32_t initial[WORDS], expected[WORDS];
    for (unsigned i = 0; i < WORDS; i++) initial[i] = 0xc1000000u + i * 0x103u;
    initial[GUARD + 10] = 0x40700000u; // 3.75f
    initial[GUARD + 11] = 0xc0000000u; // -2.0f
    initial[GUARD + 12] = 0x80000000u;
    initial[GUARD + 13] = 0x87654321u;
    memcpy(expected, initial, sizeof expected);
    // Independent arithmetic/memory model of Program.cs, not generated-source matching.
    expected[GUARD] = 6 * (3 + 4);
    expected[GUARD + 1] = 6 + (3 + 4);
    expected[GUARD + 2] = 77;
    expected[GUARD + 3] = 99;
    expected[GUARD + 4] = initial[GUARD + 3] + 7;
    expected[GUARD + 5] = 13;
    expected[GUARD + 6] = 10 + 11;
    expected[GUARD + 7] = initial[GUARD + 7] + 5;
    expected[GUARD + 8] = 0x40400000u; // max(-2, trunc(3.75))
    expected[GUARD + 9] = 0x4f000000u; // float(2^31)
    expected[GUARD + 14] = 0x543u;

    unsigned failures = 0;
    for (NSString *mode in @[@"optimized", @"debug"]) {
        NSError *error = nil;
        NSString *path = [@(argv[1]) stringByAppendingPathComponent:[mode stringByAppendingString:@".metal"]];
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion2_4;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"main0"];
        id<MTLComputePipelineState> pipeline = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 2; }
        id<MTLBuffer> data = [device newBufferWithBytes:initial length:sizeof initial options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:data offset:GUARD * sizeof(uint32_t) atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
        if (command.error) { fprintf(stderr, "%s\n", command.error.description.UTF8String); return 2; }
        const uint32_t *got = data.contents;
        unsigned bad = 0;
        for (unsigned i = 0; i < WORDS; i++) if (got[i] != expected[i]) {
            fprintf(stderr, "%s word %u: got %#x, expected %#x\n", mode.UTF8String, i, got[i], expected[i]); bad++;
        }
        failures += bad;
        printf("%s: %u words, %u mismatches\n", mode.UTF8String, WORDS, bad);
    }
    printf("device: %s\n", device.name.UTF8String);
    return failures != 0;
} }
