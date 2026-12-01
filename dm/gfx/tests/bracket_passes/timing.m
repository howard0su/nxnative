// Synthetic bracket-pass kernels: shared read-only inputs, disjoint outputs per invocation.
// r <metallib> <input.bin> <expected.bin> <threads> <per group> <dispatches> <repetitions> [more metallibs...]
// Checks every word after every repetition, including untouched inputs and guard words.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int ac, const char **av) { @autoreleasepool {
    if (ac < 8) { fprintf(stderr, "usage: r <metallib> <input.bin> <expected.bin> <threads> <per group> <dispatches> <repetitions> [more metallibs...]\n"); return 2; }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return 77;
    NSError *error = nil;
    NSMutableArray<id<MTLComputePipelineState>> *pipelines = [NSMutableArray new];
    id<MTLFunction> firstFunction = nil;
    for (int index = 0; index < ac - 7; index++) {
        const char *path = av[index ? index + 7 : 1];
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&error];
        if (!library) { fprintf(stderr, "%s\n", error.description.UTF8String); return 2; }
        id<MTLFunction> function = [library newFunctionWithName:@"main0"];
        if (function.functionConstantsDictionary.count)
            function = [library newFunctionWithName:@"main0" constantValues:[MTLFunctionConstantValues new] error:&error];
        if (!function) { fprintf(stderr, "%s\n", error ? error.localizedDescription.UTF8String : "missing main0"); return 2; }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) { fprintf(stderr, "%s\n", error.description.UTF8String); return 2; }
        [pipelines addObject:pipeline];
        if (!firstFunction) firstFunction = function;
    }
    NSData *input = [NSData dataWithContentsOfFile:@(av[2])];
    NSData *expected = [NSData dataWithContentsOfFile:@(av[3])];
    if (!input.length || input.length != expected.length || input.length % sizeof(uint32_t)) return 2;
    NSUInteger threads = strtoul(av[4], NULL, 10), perGroup = strtoul(av[5], NULL, 10);
    NSUInteger dispatches = strtoul(av[6], NULL, 10), repetitions = strtoul(av[7], NULL, 10);
    if (!threads || !perGroup || !dispatches || !repetitions) return 2;
    id<MTLBuffer> data = [device newBufferWithLength:input.length options:MTLResourceStorageModeShared];
    id<MTLArgumentEncoder> encoder = [firstFunction newArgumentEncoderWithBufferIndex:0];
    id<MTLBuffer> arguments = [device newBufferWithLength:encoder.encodedLength options:MTLResourceStorageModeShared];
    [encoder setArgumentBuffer:arguments offset:0];
    [encoder setBuffer:data offset:0 atIndex:0];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    double *samples = calloc(repetitions * pipelines.count, sizeof(double));
    if (!data || !arguments || !queue || !samples) return 2;
    // Three untimed warmups per pipeline; all libraries and pipelines are loaded before timing.
    // Rotate and reverse pipeline order across samples to distribute clock drift. Dispatches write the same values
    // to disjoint invocation slices; a buffer barrier orders successive dispatches' writes.
    for (NSUInteger repetition = 0; repetition < repetitions + 3; repetition++) {
        for (NSUInteger slot = 0; slot < pipelines.count; slot++) { @autoreleasepool {
            NSUInteger index = (repetition + (repetition % 2 ? pipelines.count - 1 - slot : slot)) % pipelines.count;
            memcpy(data.contents, input.bytes, input.length);
            id<MTLCommandBuffer> command = [queue commandBuffer];
            id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
            [compute setComputePipelineState:pipelines[index]];
            [compute setBuffer:arguments offset:0 atIndex:0];
            [compute useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            for (NSUInteger i = 0; i < dispatches; i++) {
                [compute dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(perGroup, 1, 1)];
                if (i + 1 < dispatches) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [compute endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.error) { fprintf(stderr, "%s\n", command.error.description.UTF8String); return 2; }
            if (memcmp(data.contents, expected.bytes, expected.length)) {
                const uint32_t *actual = data.contents, *wanted = expected.bytes;
                for (NSUInteger i = 0; i < expected.length / sizeof(uint32_t); i++) if (actual[i] != wanted[i]) {
                    fprintf(stderr, "word %zu: got %u, expected %u\n", i, actual[i], wanted[i]); break;
                }
                return 1;
            }
            if (repetition >= 3) samples[index * repetitions + repetition - 3] = (command.GPUEndTime - command.GPUStartTime) * 1000.0 / (double)dispatches;
        }}
    }
    printf("device %s\nverified %zu words per sample\n", device.name.UTF8String, expected.length / sizeof(uint32_t));
    for (NSUInteger index = 0; index < pipelines.count; index++) {
        double *values = samples + index * repetitions;
        qsort(values, repetitions, sizeof(double), compare);
        printf("gpu %zu %.6f %.6f %.6f\n", index, values[repetitions / 2], values[0], values[repetitions - 1]);
    }
    free(samples);
    return 0;
}}
