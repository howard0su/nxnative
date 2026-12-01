// The production live-source loader must accept the same nesting budget as offline Metal,
// without Xcode or flattening the shader. Exercise real source compilation and GPU output.
#include "../nvn/nvn_mtl.m"

void *front_metal_layer(void) { return NULL; }
module_t *module_of(const void *p) { (void)p; return NULL; }
module_t *g_mod; int g_nmod;
void svc_thread_dump(void) {}
uint64_t now_ns(void) { return bp_now(); }

static int checks, failed;
#define EXPECT(name, want, got) do { checks++; uint64_t w_ = (want), g_ = (got); if (w_ != g_) { failed++; fprintf(stderr, "%s: expected %llu, got %llu\n", name, (unsigned long long)w_, (unsigned long long)g_); } } while (0)

static MTLCompileOptions *plain_options(void) {
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_0;
    options.preserveInvariance = YES;
    options.mathMode = MTLMathModeRelaxed;
    return options;
}

static NSString *expression(unsigned depth) {
    NSMutableString *source = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void main0(device uint* out [[buffer(0)]]) { out[0] = "];
    for (unsigned i = 0; i < depth; i++) [source appendString:@"("];
    [source appendString:@"(out[0] + 1u)"];
    for (unsigned i = 0; i < depth; i++) [source appendString:@")"];
    [source appendString:@"; }\n"];
    return source;
}

static NSString *ladder(unsigned depth) {
    NSMutableString *source = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void main0(device uint* out [[buffer(0)]]) { uint n = out[0];\n"];
    for (unsigned i = 0; i < depth; i++) [source appendFormat:@"if (n > %uu) { out[1] = %uu;\n", i, i + 1];
    for (unsigned i = 0; i < depth; i++) [source appendString:@"}\n"];
    [source appendString:@"}\n"];
    return source;
}

static id<MTLLibrary> load_source(NSString *directory, NSString *suffix, NSString *source, NSError **error) {
    static unsigned sequence;
    NSString *key = [NSString stringWithFormat:@"%016x", ++sequence];
    NSString *stem = [key stringByAppendingString:suffix];
    NSString *path = [[directory stringByAppendingPathComponent:stem] stringByAppendingString:@".runtime.metal"];
    EXPECT("source fixture written", 1, [source writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil]);
    g_live_shaders[key] = @{@"stage": @"vertex", @"directory": directory};
    id<MTLLibrary> lib = lib_from_file([[directory stringByAppendingPathComponent:stem] stringByAppendingString:@".metallib"], error);
    if (lib) EXPECT("source library retains its content tag", 1,
        [objc_getAssociatedObject(lib, &g_lib_tag) isEqual:lib_digest(source.UTF8String, [source lengthOfBytesUsingEncoding:NSUTF8StringEncoding])]);
    return lib;
}

static void run_kernel(id<MTLLibrary> lib, const uint32_t *input, const uint32_t *expected, NSUInteger words) {
    NSError *error = nil;
    id<MTLFunction> function = [lib newFunctionWithName:@"main0"];
    id<MTLComputePipelineState> pipeline = function ? [g_dev newComputePipelineStateWithFunction:function error:&error] : nil;
    EXPECT("runtime-source pipeline", 1, pipeline != nil);
    if (!pipeline) { fprintf(stderr, "pipeline: %s\n", error.localizedDescription.UTF8String); return; }
    id<MTLBuffer> data = [g_dev newBufferWithBytes:input length:words * sizeof(*input) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [g_dev newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
    [compute setComputePipelineState:pipeline];
    [compute setBuffer:data offset:0 atIndex:0];
    [compute dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [compute endEncoding]; [command commit]; [command waitUntilCompleted];
    EXPECT("runtime-source dispatch", 0, command.error != nil);
    const uint32_t *actual = data.contents;
    for (NSUInteger i = 0; i < words; i++) EXPECT("runtime-source output word", expected[i], actual[i]);
}

int main(void) { @autoreleasepool {
    g_dev = MTLCreateSystemDefaultDevice();
    if (!g_dev) return 77;
    // Configure the dictionary directly: the loader must use existing source-cache entries,
    // without launching the translator or the command-line Metal compiler.
    live_configure();
    g_live_shaders = [NSMutableDictionary dictionary];
    char temporary[] = "/tmp/t_runtime_source.XXXXXX";
    if (!mkdtemp(temporary)) return 2;
    NSString *directory = @(temporary);

    NSError *error = nil;
    id<MTLLibrary> rejected = [g_dev newLibraryWithSource:expression(300) options:plain_options() error:&error];
    EXPECT("control: default compiler rejects deep source", 1, rejected == nil && [error.localizedDescription containsString:@"bracket nesting level exceeded maximum of 256"]);

    MTLCompileOptions *options = [MTLCompileOptions new];
    error = nil;
    EXPECT("runtime compiler argument hook is available", 1, live_source_configure(options, &error));
    EXPECT("runtime language", MTLLanguageVersion4_0, options.languageVersion);
    EXPECT("runtime invariance", 1, options.preserveInvariance);
    EXPECT("runtime math mode", MTLMathModeRelaxed, options.mathMode);
    error = nil;
    EXPECT("missing hook is rejected safely", 0, live_source_configure((id)[NSObject new], &error));
    EXPECT("missing hook reports unsupported compiler", MTLLibraryErrorUnsupported, error.code);
    EXPECT("missing hook explains required depth", 1, [error.localizedDescription containsString:@"bracket-depth=1024"]);
    EXPECT("missing hook tolerates no error destination", 0, live_source_configure((id)[NSObject new], NULL));

    const unsigned depths[] = {64, 300, 600, 1020};
    for (unsigned i = 0; i < sizeof(depths) / sizeof(*depths); i++) {
        error = nil;
        id<MTLLibrary> lib = load_source(directory, i & 1 ? @"_bx" : @"_b", expression(depths[i]), &error);
        EXPECT("deep expression loaded", 1, lib != nil);
        if (lib) {
            const uint32_t input[] = {41}, expected[] = {42};
            run_kernel(lib, input, expected, 1);
        } else fprintf(stderr, "depth %u: %s\n", depths[i], error.localizedDescription.UTF8String);
    }
    const unsigned ladder_depths[] = {300, 600};
    for (unsigned d = 0; d < sizeof(ladder_depths) / sizeof(*ladder_depths); d++) {
        unsigned depth = ladder_depths[d];
        error = nil;
        id<MTLLibrary> lib = load_source(directory, @"_b", ladder(depth), &error);
        EXPECT("deep ladder loaded", 1, lib != nil);
        if (!lib) { fprintf(stderr, "ladder %u: %s\n", depth, error.localizedDescription.UTF8String); continue; }
        const uint32_t limits[] = {0, 1, 31, 32, 128, depth - 1, depth, depth + 1};
        for (unsigned i = 0; i < sizeof(limits) / sizeof(*limits); i++) {
            uint32_t input[] = {limits[i], 0}, expected[] = {limits[i], MIN(limits[i], depth)};
            run_kernel(lib, input, expected, 2);
        }
    }
    error = nil;
    rejected = load_source(directory, @"_b", expression(1025), &error);
    EXPECT("compiler still enforces the 1024 bound", 1, rejected == nil && [error.localizedDescription containsString:@"maximum of 1024"]);
    error = nil;
    rejected = load_source(directory, @"_b", @"kernel void main0( {", &error);
    EXPECT("unrelated source errors still propagate", 1, rejected == nil && [error.domain isEqual:MTLLibraryErrorDomain] && error.code == MTLLibraryErrorCompileFailure);
    [NSFileManager.defaultManager removeItemAtPath:directory error:nil];
    g_live_shaders = nil;
    printf("runtime-source: %d checks, %d failed\n", checks, failed);
    return failed != 0;
}}
