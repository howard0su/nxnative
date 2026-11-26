namespace Ryujinx.Graphics.Shader.CodeGen.Metal
{
    public sealed record MetalArgument(int Id, int Binding, string Name, string Type, bool Atomic, string TableElement = null,
        string PoolKind = null, bool TextureDepth = false);
    public sealed record MetalInterfaceField(string Name, string Type, string Attribute);
    public sealed record MetalMeshBody(bool Resources, bool ThreadId, bool GroupId, bool LaneId, bool Payload);
    public sealed record MetalReflection(
        string Entry,
        string EntryZeroDepth,
        MetalArgument[] Arguments,
        MetalInterfaceField[] Inputs,
        MetalInterfaceField[] Outputs,
        MetalMeshBody MeshBody = null,
        string EntryTyped = null,
        bool BlendFixup = false);
}
