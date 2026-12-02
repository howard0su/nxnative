namespace Ryujinx.Graphics.Shader.CodeGen.Metal
{
    public sealed record MetalFirstStore(string Buffer, int Word, uint Value);
    public sealed record MetalArgument(int Id, int Binding, string Name, string Type, bool Atomic, string TableElement = null,
        string PoolKind = null, bool TextureDepth = false, int? BorderBit = null);
    public sealed record MetalInterfaceField(string Name, string Type, string Attribute);
    public sealed record MetalMeshBody(bool Resources, bool ThreadId, bool GroupId, bool LaneId, bool Payload);
    public sealed record MetalLoopSite(int Site, string Function, bool Barrier);
    // A tile read's coordinate: X and Y are the uniform references of a sample at this pixel's position, or Locn is
    // the interpolated output a projective sample divides by its own w (MetalGenerator.TileProjective).
    public sealed record MetalTileSample(string Texture, int[] X, int[] Y, int Locn = -1);
    public sealed record MetalTileFetch(MetalTileSample[] Samples, string[] MixedTextures);
    public sealed record MetalVertexShadow(int Location, int Float, int? Other, bool SignedOther);
    public sealed record MetalReflection(
        string Entry,
        string EntryZeroDepth,
        MetalArgument[] Arguments,
        MetalInterfaceField[] Inputs,
        MetalInterfaceField[] Outputs,
        MetalMeshBody MeshBody = null,
        string EntryTyped = null,
        bool BlendFixup = false,
        bool MayDiscard = false,
        System.Collections.Generic.IReadOnlyDictionary<string, int> FixedUniformBytes = null,
        System.Collections.Generic.IReadOnlyDictionary<int, MetalDriverRead> DriverReads = null,
        int ThreadgroupSpillBytes = 0,
        MetalLoopSite[] LoopSites = null,
        string EntryAlpha = null,
        string EntryEarly = null,
        bool EarlyReadOnly = false,
        bool EntryTypedDual = false,
        bool EntryTypedLogic = false,
        string EntryDiscard = null,
        string EntryGeometryCapture = null,
        string EntryTransformFeedback = null,
        bool ViewportMask = false,
        MetalTileFetch TileFetch = null,
        bool VertexPull = false,
        MetalVertexShadow[] VertexShadows = null,
        bool FarPlane = false,
        int[] ScreenLocations = null,
        MetalFirstStore[] FirstStores = null);

    public sealed record MetalDriverRead(int[] Vec4Offsets, bool Dynamic);
}
