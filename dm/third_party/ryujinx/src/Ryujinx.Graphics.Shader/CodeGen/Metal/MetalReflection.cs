namespace Ryujinx.Graphics.Shader.CodeGen.Metal
{
    public sealed record MetalArgument(int Id, int Binding, string Name, string Type, bool Atomic, string TableElement = null);
    public sealed record MetalInterfaceField(string Name, string Type, string Attribute);
    public sealed record MetalReflection(
        string Entry,
        string EntryZeroDepth,
        MetalArgument[] Arguments,
        MetalInterfaceField[] Inputs,
        MetalInterfaceField[] Outputs);
}
