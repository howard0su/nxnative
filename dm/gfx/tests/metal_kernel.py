"""Run one compute function on this Mac's GPU over a small buffer of 32-bit words and read the words back.
Used by the tests that check an atomic's arithmetic on the GPU (test_dmsh_float_add.py, test_dmsh_ampere_alu.py)."""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import dmsh_chain   # noqa: E402

RUNNER = r'''#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
// r <metallib or metal source> <function> <binding mode> <threads> <threads per group> <buffer index> <words...>
int main(int ac, char **av) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError *e = nil;
    NSString *path = @(av[1]); id<MTLLibrary> l;
    if ([path.pathExtension isEqualToString:@"metal"]) {
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_0;
        l = src ? [d newLibraryWithSource:src options:options error:&e] : nil;
    } else l = [d newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    if (!l) { puts(e.description.UTF8String); return 2; }
    NSString *name = @(av[2]);
    id<MTLFunction> f = [l newFunctionWithName:name];
    if (f.functionConstantsDictionary.count)
        f = [l newFunctionWithName:name constantValues:[MTLFunctionConstantValues new] error:&e];
    if (!f) { fprintf(stderr, "%s\n", e ? e.localizedDescription.UTF8String : "missing Metal function"); return 2; }
    id<MTLComputePipelineState> ps = [d newComputePipelineStateWithFunction:f error:&e]; if (!ps) { puts(e.description.UTF8String); return 2; }
    int n = ac - 7, mode = atoi(av[3]); id<MTLBuffer> b = [d newBufferWithLength:4 * (n > 4 ? n : 4) options:MTLResourceStorageModeShared]; memset(b.contents, 0, b.length);
    for (int i = 0; i < n; i++) ((unsigned *)b.contents)[i] = (unsigned)strtoul(av[7 + i], 0, 16);
    id<MTLCommandQueue> q = [d newCommandQueue]; id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [c computeCommandEncoder];
    [ce setComputePipelineState:ps];
    id<MTLTexture> image = nil;
    id<MTLTexture> atomicImage = nil;
    __attribute__((objc_precise_lifetime)) NSMutableArray<id<MTLSamplerState>> *samplers = nil;
    if (mode) {
        id<MTLArgumentEncoder> ae = [f newArgumentEncoderWithBufferIndex:0];
        id<MTLBuffer> ab = [d newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared]; [ae setArgumentBuffer:ab offset:0];
        if (mode == 4) {
            const uint32_t words[8] = {10, 11, 12, 13, 14, 15, 16, 17};
            const uint32_t bounds[4] = {0, (uint32_t)n, 0, 0};
            const uint32_t size[4] = {((const uint32_t *)b.contents)[1], 0, 0, 0};
            id<MTLBuffer> uniform = [d newBufferWithBytes:words length:sizeof words options:MTLResourceStorageModeShared];
            id<MTLBuffer> storageBounds = [d newBufferWithBytes:bounds length:sizeof bounds options:MTLResourceStorageModeShared];
            id<MTLBuffer> sizes = [d newBufferWithBytes:size length:sizeof size options:MTLResourceStorageModeShared];
            [ae setBuffer:uniform offset:0 atIndex:0]; [ce useResource:uniform usage:MTLResourceUsageRead];
            [ae setBuffer:storageBounds offset:0 atIndex:1]; [ce useResource:storageBounds usage:MTLResourceUsageRead];
            [ae setBuffer:sizes offset:0 atIndex:2]; [ce useResource:sizes usage:MTLResourceUsageRead];
            [ae setBuffer:b offset:0 atIndex:3];
        } else if (mode == 2) {
            id<MTLBuffer> sb = [d newBufferWithLength:256 options:MTLResourceStorageModeShared]; memset(sb.contents, 0, 256);
            ((unsigned *)sb.contents)[1] = (unsigned)(n > 4 ? n : 4);
            [ae setBuffer:sb offset:0 atIndex:0]; [ae setBuffer:b offset:0 atIndex:1];
            [ce useResource:sb usage:MTLResourceUsageRead];
        } else if (mode != 3) [ae setBuffer:b offset:0 atIndex:0];
        if (mode == 3) {
            uint32_t support[16 * 4] = {0};
            support[13 * 4] = 0x3f800000u;
            id<MTLBuffer> supportBuffer = [d newBufferWithBytes:support length:sizeof support options:MTLResourceStorageModeShared];
            uint32_t words[64] = {0};
            words[5] = 1234;
            words[9] = 5678;
            const uint32_t size[4] = {32};
            id<MTLBuffer> uniform = [d newBufferWithBytes:words length:sizeof words options:MTLResourceStorageModeShared];
            id<MTLBuffer> sizes = [d newBufferWithBytes:size length:sizeof size options:MTLResourceStorageModeShared];
            [ae setBuffer:supportBuffer offset:0 atIndex:0];
            [ae setBuffer:uniform offset:0 atIndex:1];
            [ae setBuffer:sizes offset:0 atIndex:2];
            [ae setBuffer:b offset:0 atIndex:3];
            [ce useResource:supportBuffer usage:MTLResourceUsageRead];
            [ce useResource:uniform usage:MTLResourceUsageRead];
            [ce useResource:sizes usage:MTLResourceUsageRead];
            MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:2 height:1 mipmapped:NO];
            desc.storageMode = MTLStorageModeShared;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            MTLRegion region = MTLRegionMake2D(0, 0, 2, 1);
            image = [d newTextureWithDescriptor:desc];
            const uint32_t pixels[] = {29, 100};
            [image replaceRegion:region mipmapLevel:0 withBytes:pixels bytesPerRow:sizeof pixels];
            desc.pixelFormat = MTLPixelFormatR32Sint;
            desc.usage |= MTLTextureUsageShaderAtomic;
            atomicImage = [d newTextureWithDescriptor:desc];
            const int32_t atomicPixels[] = {-4, 99};
            [atomicImage replaceRegion:region mipmapLevel:0 withBytes:atomicPixels bytesPerRow:sizeof atomicPixels];
            desc.pixelFormat = MTLPixelFormatR32Float;
            desc.usage = MTLTextureUsageShaderRead;
            id<MTLTexture> texture = [d newTextureWithDescriptor:desc];
            const float texels[] = {0.25f, 0.75f};
            [texture replaceRegion:region mipmapLevel:0 withBytes:texels bytesPerRow:sizeof texels];
            id<MTLTexture> dummyTexture = [d newTextureWithDescriptor:desc];
            const float dummyTexels[] = {0.5f, 0.5f};
            [dummyTexture replaceRegion:region mipmapLevel:0 withBytes:dummyTexels bytesPerRow:sizeof dummyTexels];
            MTLSamplerDescriptor *sampler = [MTLSamplerDescriptor new];
            sampler.supportArgumentBuffers = YES;
            samplers = [NSMutableArray new];
            [ae setTexture:image atIndex:4];
            [ae setTexture:atomicImage atIndex:5];
            [ae setTexture:texture atIndex:6];
            [samplers addObject:[d newSamplerStateWithDescriptor:sampler]];
            [ae setSamplerState:samplers.lastObject atIndex:7];
            desc.textureType = MTLTextureType2DArray;
            desc.width = 1;
            desc.arrayLength = 2;
            desc.pixelFormat = MTLPixelFormatDepth32Float;
            id<MTLTexture> depth = [d newTextureWithDescriptor:desc];
            const float depths[] = {0.25f, 0.75f};
            for (NSUInteger i = 0; i < 2; i++)
                [depth replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 slice:i withBytes:&depths[i]
                         bytesPerRow:sizeof(float) bytesPerImage:sizeof(float)];
            sampler.compareFunction = MTLCompareFunctionLess;
            [ae setTexture:depth atIndex:8];
            [samplers addObject:[d newSamplerStateWithDescriptor:sampler]];
            [ae setSamplerState:samplers.lastObject atIndex:9];
            desc.textureType = MTLTextureTypeCubeArray;
            desc.width = desc.height = 2;
            desc.mipmapLevelCount = 2;
            desc.pixelFormat = MTLPixelFormatR32Float;
            id<MTLTexture> cube = [d newTextureWithDescriptor:desc];
            for (NSUInteger slice = 0; slice < 12; slice++) {
                const float mip0[] = {0, 0, 0, 0};
                const float mip1 = slice / 16.0f;
                [cube replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 slice:slice withBytes:mip0
                        bytesPerRow:2 * sizeof(float) bytesPerImage:sizeof mip0];
                [cube replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:1 slice:slice withBytes:&mip1
                        bytesPerRow:sizeof(float) bytesPerImage:sizeof(float)];
            }
            sampler.compareFunction = MTLCompareFunctionNever;
            sampler.mipFilter = MTLSamplerMipFilterNearest;
            [ae setTexture:cube atIndex:10];
            [samplers addObject:[d newSamplerStateWithDescriptor:sampler]];
            [ae setSamplerState:samplers.lastObject atIndex:11];
            const uint64_t textureEntries[] = {2, 0, texture.gpuResourceID._impl, texture.gpuResourceID._impl, dummyTexture.gpuResourceID._impl};
            const uint64_t samplerEntries[] = {2, 0, samplers[0].gpuResourceID._impl, samplers[0].gpuResourceID._impl, samplers[0].gpuResourceID._impl};
            id<MTLBuffer> textureTable = [d newBufferWithBytes:textureEntries length:sizeof textureEntries options:MTLResourceStorageModeShared];
            id<MTLBuffer> samplerTable = [d newBufferWithBytes:samplerEntries length:sizeof samplerEntries options:MTLResourceStorageModeShared];
            [ae setBuffer:textureTable offset:0 atIndex:12];
            [ae setBuffer:samplerTable offset:0 atIndex:13];
            [ce useResource:textureTable usage:MTLResourceUsageRead];
            [ce useResource:samplerTable usage:MTLResourceUsageRead];
            [ce useResource:dummyTexture usage:MTLResourceUsageRead];
            [ce useResource:image usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [ce useResource:atomicImage usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [ce useResource:texture usage:MTLResourceUsageRead];
            [ce useResource:depth usage:MTLResourceUsageRead];
            [ce useResource:cube usage:MTLResourceUsageRead];
            MTLTextureDescriptor *msDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                width:1 height:1 mipmapped:NO];
            msDesc.textureType = MTLTextureType2DMultisample;
            msDesc.sampleCount = 4;
            msDesc.storageMode = MTLStorageModePrivate;
            msDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> msaa = [d newTextureWithDescriptor:msDesc];
            id<MTLCommandBuffer> clear = [[d newCommandQueue] commandBuffer];
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = msaa;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(1, 0, 0, 1);
            [[clear renderCommandEncoderWithDescriptor:pass] endEncoding];
            [clear commit];
            [clear waitUntilCompleted];
            if (clear.error) { puts(clear.error.description.UTF8String); return 2; }
            [ae setTexture:msaa atIndex:14];
            [ce useResource:msaa usage:MTLResourceUsageRead];
        }
        [ce setBuffer:ab offset:0 atIndex:0]; [ce useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    } else [ce setBuffer:b offset:0 atIndex:atoi(av[6])];
    [ce dispatchThreads:MTLSizeMake(atoi(av[4]), 1, 1) threadsPerThreadgroup:MTLSizeMake(atoi(av[5]), 1, 1)]; [ce endEncoding]; [c commit]; [c waitUntilCompleted];
    if (c.error) { puts(c.error.description.UTF8String); return 2; }
    if (image) {
        uint32_t pixels[2];
        [image getBytes:pixels bytesPerRow:sizeof pixels fromRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0];
        if (pixels[0] != 29 || pixels[1] != 42) {
            fprintf(stderr, "image readback: %u %u (expected 29 42)\n", pixels[0], pixels[1]);
            return 2;
        }
        int32_t atomicPixels[2];
        [atomicImage getBytes:atomicPixels bytesPerRow:sizeof atomicPixels fromRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0];
        if (atomicPixels[0] != -7 || atomicPixels[1] != 99) {
            fprintf(stderr, "atomic image readback: %d %d (expected -7 99)\n", atomicPixels[0], atomicPixels[1]);
            return 2;
        }
    }
    for (int i = 0; i < n; i++) printf("%08x%c", ((const unsigned *)b.contents)[i], i + 1 < n ? ' ' : '\n');
    return 0;
} }
'''


def run(msl, function, words, threads, per_group=32, argument_buffer=False, texture_fixture=False, buffer_index=0, *, runtime=False, uniform_fixture=False):
    """words (ints) after threads run function of msl; argument_buffer: the function takes them as entry 0 of an argument buffer at index 0, as translated shaders do"""
    return run_cases(msl, function, [words], threads, per_group, argument_buffer, texture_fixture, buffer_index,
                     runtime=runtime, uniform_fixture=uniform_fixture)[0]


def run_cases(msl, function, cases, threads, per_group=32, argument_buffer=False, texture_fixture=False, buffer_index=0, *, runtime=False, uniform_fixture=False):
    """Build the runner and offline library once, then read back independent GPU runs."""
    with tempfile.TemporaryDirectory() as w:
        w = Path(w); (w / 'k.metal').write_text(msl); (w / 'r.m').write_text(RUNNER)
        product = w / 'k.metal'
        if not runtime:
            subprocess.run([*dmsh_chain.mac_metal(), str(product), '-o', str(w / 'k.air')], check=True, capture_output=True)
            product = w / 'k.metallib'
            subprocess.run(['xcrun', '-sdk', 'macosx', 'metallib', str(w / 'k.air'), '-o', str(product)], check=True, capture_output=True)
        subprocess.run(['clang', '-fobjc-arc', '-framework', 'Metal', '-framework', 'Foundation', str(w / 'r.m'), '-o', str(w / 'r')], check=True, capture_output=True)
        mode = 4 if uniform_fixture else 3 if texture_fixture else 2 if (argument_buffer and 'cp_c27' in msl) else int(argument_buffer)
        command = [str(w / 'r'), str(product), function, str(mode), str(threads), str(per_group), str(buffer_index)]
        results = []
        for index, words in enumerate(cases):
            out = subprocess.run([*command, *(f'{x:08x}' for x in words)], capture_output=True, text=True)
            if out.returncode:
                raise AssertionError(f'GPU case {index}: {out.stdout}{out.stderr}')
            results.append([int(x, 16) for x in out.stdout.split()])
        return results
