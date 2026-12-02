using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.StructuredIr;
using System;
using System.Collections.Generic;
using System.Linq;

namespace Ryujinx.Graphics.Shader.CodeGen.Metal
{
    sealed partial class MetalGenerator
    {
        private readonly Dictionary<(AstOperation, int), int[]> _uniformTests = new();
        private readonly Dictionary<AstOperation, MetalFirstStore> _firstStores = new();

        // Break the switch reconstruction that makes Apple's GPU compiler explode on nested fall-through tests.
        // Read at each comparison, even if the AST shares one SSA load. Driver banks keep their ordinary reads.
        private void FindUniformTests()
        {
            var tests = new List<(AstOperation Op, int Side, int[] Word)>();
            void Visit(IAstNode node)
            {
                if (node is AstBlock block)
                {
                    if (block.Condition != null) Visit(block.Condition);
                    foreach (var child in block) Visit(child);
                }
                else if (node is AstAssignment assignment) Visit(assignment.Source);
                else if (node is AstOperation op)
                {
                    if (op.Inst is Instruction.CompareEqual or Instruction.CompareNotEqual)
                        for (int i = 0; i < 2; i++)
                            if (op.GetSource(1 - i) is AstOperand { Type: OperandType.Constant } &&
                                UniformWordRead(Resolve(op.GetSource(i))) is int[] word &&
                                _parameters.Properties.ConstantBuffers.TryGetValue(word[0], out BufferDefinition buffer) &&
                                int.TryParse(buffer.Name[(buffer.Name.LastIndexOf("_c", StringComparison.Ordinal) + 2)..], out int bank) && bank >= 3)
                                tests.Add((op, i, word));
                    for (int i = 0; i < op.SourcesCount; i++) Visit(op.GetSource(i));
                }
            }
            foreach (var function in _functions) Visit(function.MainBlock);
            foreach (var group in tests.GroupBy(t => (t.Word[0], t.Word[1], t.Word[2])).Where(g => g.Count() > 1))
                foreach (var test in group) _uniformTests[(test.Op, test.Side)] = test.Word;
        }

        private static IAstNode Resolve(IAstNode node)
        {
            for (int i = 0; i < 64; i++)
            {
                IAstNode next = SingleDefinition(node);
                if (next == node) return node;
                node = next;
            }
            return node;
        }

        // The guest's reset races other workgroups on Apple GPUs; the host orders it before dispatch, as on the
        // legacy route. A small abstract interpreter for the compute preamble. Linear expressions prove the same singleton
        // tests as legacy first_store (group << log2(local size) == -local), and First tracks constants held by
        // locals across split singleton blocks. Unknown values never authorize a store. No shader text is read.
        private sealed record FirstValue(long[] Linear = null, int TrueZeros = 0, int FalseZeros = 0, uint? First = null);
        private static readonly FirstValue UnknownFirst = new();

        private void FindFirstStores()
        {
            var defs = _parameters.Definitions;
            if (Stage != ShaderStage.Compute || _meshMemoryId.HasValue || defs.ComputeLocalSizeZ != 1) return;
            int[] size = [defs.ComputeLocalSizeX, defs.ComputeLocalSizeY, defs.ComputeLocalSizeZ];
            // Legacy's flat preamble tests x only; the two-dimensional form also explicitly tests group z.
            int required = size[1] == 1 ? 0b001001 : 0b111011;
            var env = new Dictionary<AstOperand, FirstValue>();
            bool closed = false, invalid = false;
            FirstValue ConstantValue(uint value) => new([unchecked((int)value), 0, 0, 0, 0, 0, 0], First: value);
            FirstValue Value(IAstNode node, Dictionary<AstOperand, FirstValue> values, int budget = 64)
            {
                if (budget == 0) return UnknownFirst;
                if (node is AstOperand operand)
                    return operand.Type == OperandType.Constant ? ConstantValue((uint)operand.Value) : values.GetValueOrDefault(operand, UnknownFirst);
                if (node is not AstOperation op) return UnknownFirst;
                if (op.Inst == Instruction.Load && op.StorageKind == StorageKind.Input && op.SourcesCount == 2 &&
                    op.GetSource(0) is AstOperand { Type: OperandType.Constant } io &&
                    op.GetSource(1) is AstOperand { Type: OperandType.Constant, Value: >= 0 and < 3 } axis &&
                    (IoVariable)io.Value is IoVariable.ThreadId or IoVariable.CtaId)
                {
                    long[] form = new long[7];
                    form[1 + axis.Value + ((IoVariable)io.Value == IoVariable.CtaId ? 3 : 0)] = 1;
                    // A flat reset proves x only. Group y/z may select different lists, so their values
                    // cannot be treated as zero when proving the reset's address or value constant.
                    bool knownZero = size[1] != 1 || axis.Value == 0 ||
                        (IoVariable)io.Value == IoVariable.ThreadId && size[axis.Value] == 1;
                    return new(form, First: knownZero ? 0u : null);
                }
                var a = op.SourcesCount > 0 ? Value(op.GetSource(0), values, budget - 1) : UnknownFirst;
                var b = op.SourcesCount > 1 ? Value(op.GetSource(1), values, budget - 1) : UnknownFirst;
                uint? first = null;
                if (a.First is uint x && (op.SourcesCount == 1 || b.First.HasValue))
                {
                    uint y = b.First ?? 0;
                    first = op.Inst switch
                    {
                        Instruction.Copy => x, Instruction.Add => unchecked(x + y), Instruction.Subtract => unchecked(x - y),
                        Instruction.Negate => unchecked(0u - x), Instruction.BitwiseNot => ~x,
                        Instruction.ShiftLeft => x << (int)(y & 31),
                        Instruction.CompareEqual => x == y ? 1u : 0u, Instruction.CompareNotEqual => x != y ? 1u : 0u,
                        Instruction.LogicalNot => x == 0 ? 1u : 0u,
                        Instruction.LogicalAnd => x != 0 && y != 0 ? 1u : 0u,
                        Instruction.LogicalOr => x != 0 || y != 0 ? 1u : 0u,
                        _ => null,
                    };
                }
                long[] linear = null;
                if (op.Inst == Instruction.Copy) return a;
                if (op.Inst is Instruction.Negate or Instruction.BitwiseNot && a.Linear != null)
                {
                    linear = a.Linear.Select(v => -v).ToArray();
                    if (op.Inst == Instruction.BitwiseNot) linear[0]--;
                }
                if (op.Inst is Instruction.Add or Instruction.Subtract && a.Linear != null && b.Linear != null)
                    linear = a.Linear.Zip(b.Linear, (x, y) => x + (op.Inst == Instruction.Add ? y : -y)).ToArray();
                if (op.Inst == Instruction.ShiftLeft && a.Linear != null && b.Linear != null &&
                    b.Linear.Skip(1).All(v => v == 0) && b.Linear[0] is >= 0 and < 31)
                    linear = a.Linear.Select(v => v << (int)b.Linear[0]).ToArray();
                int yes = 0, no = 0;
                if (op.Inst == Instruction.LogicalNot) (yes, no) = (a.FalseZeros, a.TrueZeros);
                if (op.Inst == Instruction.LogicalAnd) (yes, no) = (a.TrueZeros | b.TrueZeros, a.FalseZeros & b.FalseZeros);
                if (op.Inst == Instruction.LogicalOr) (yes, no) = (a.TrueZeros & b.TrueZeros, a.FalseZeros | b.FalseZeros);
                if (op.Inst is Instruction.CompareEqual or Instruction.CompareNotEqual && a.Linear != null && b.Linear != null)
                {
                    long[] diff = a.Linear.Zip(b.Linear, (x, y) => x - y).ToArray();
                    // Each recognized axis is a complete global coordinate, not just lane zero of every group.
                    for (int i = 0; i < 3; i++)
                    {
                        long c = diff[1 + i];
                        bool axisOnly = diff[0] == 0 && Enumerable.Range(1, 6).All(j => j == 1 + i || j == 4 + i || diff[j] == 0);
                        if (axisOnly && ((c is 1 or -1 && diff[4 + i] == c * size[i]) ||
                            (size[i] == 1 && c == 0 && diff[4 + i] is 1 or -1)))
                        {
                            int zeros = (1 << i) | (1 << (i + 3));
                            if (op.Inst == Instruction.CompareEqual) yes = zeros; else no = zeros;
                        }
                    }
                }
                return new(linear, yes, no, first);
            }

            void Walk(AstBlock block, Dictionary<AstOperand, FirstValue> values, int zeros, bool firstPath)
            {
                foreach (IAstNode node in block)
                {
                    if (closed && _firstStores.Count == 0) return;
                    if (node is AstComment) continue;
                    if (node is AstAssignment assignment && assignment.Destination is AstOperand local)
                    {
                        // Resource accesses and calls close the preamble; moving a reset before them is not proven.
                        if (HasEffect(assignment.Source)) closed = true;
                        values[local] = Value(assignment.Source, values);
                    }
                    else if (node is AstBlock nested && nested.Type == AstBlockType.If)
                    {
                        var condition = Value(nested.Condition, values);
                        var inside = new Dictionary<AstOperand, FirstValue>(values);
                        Walk(nested, inside, zeros | condition.TrueZeros, firstPath && condition.First == 1);
                        foreach (var (changed, value) in inside)
                        {
                            if (values.GetValueOrDefault(changed) == value) continue;
                            var old = values.GetValueOrDefault(changed, UnknownFirst);
                            values[changed] = new(First: condition.First == 1 ? value.First : condition.First == 0 ? old.First :
                                value.First == old.First ? old.First : null);
                        }
                    }
                    else if (node is AstOperation { Inst: Instruction.Store, StorageKind: StorageKind.StorageBuffer } store &&
                        (zeros & required) == required)
                    {
                        var word = Value(store.GetSource(2), values);
                        var value = Value(store.GetSource(3), values);
                        if (closed || !firstPath || store.SourcesCount != 4 ||
                            store.GetSource(0) is not AstOperand { Type: OperandType.Constant } binding ||
                            store.GetSource(1) is not AstOperand { Type: OperandType.Constant, Value: 0 } ||
                            word.First is not uint index || index > ushort.MaxValue || value.First is not uint bits ||
                            _firstStores.Count == 4 || !HostResetBinding(binding.Value) ||
                            !_parameters.Properties.StorageBuffers.TryGetValue(binding.Value, out var buffer))
                        { invalid = true; continue; }
                        _firstStores.Add(store, new(buffer.Name, (int)index, bits));
                    }
                    else
                    {
                        closed = true;
                        // A later singleton store, including one hidden by a loop/else, forbids a partial reset.
                        if (node is AstBlock other) Walk(other, new(values), zeros, false);
                    }
                }
            }
            Walk(_functions[0].MainBlock, env, 0, true);
            if (invalid) _firstStores.Clear();
        }

        // The host's existing reset ABI names an NVN storage register. A pointer read from a UBO or
        // a push block cannot be represented by that register, even if its Metal buffer has the same name.
        private bool HostResetBinding(int binding) => _storageDescriptors.Any(d =>
            d.Binding == binding && d.SbCbSlot == 0 &&
            d.SbCbOffset * 4 >= Constants.NxComputeStorageBase &&
            d.SbCbOffset * 4 < Constants.NxComputeStorageBase + Constants.NxComputeStorageStride * Constants.NxComputeStorageSlots &&
            (d.SbCbOffset * 4 - Constants.NxComputeStorageBase) % Constants.NxComputeStorageStride == 0);

        private static bool HasEffect(IAstNode node) => node is AstTextureOperation || node is AstOperation op &&
            (op.Inst == Instruction.Call || op.Inst.IsAtomic() || op.Inst == Instruction.Load && op.StorageKind is not
                (StorageKind.Input or StorageKind.ConstantBuffer) ||
             Enumerable.Range(0, op.SourcesCount).Any(i => HasEffect(op.GetSource(i))));
    }
}
