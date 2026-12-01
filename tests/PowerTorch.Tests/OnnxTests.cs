using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using PowerTorch.Core;
using PowerTorch.Serialization;

namespace PowerTorch.Tests;

public sealed class OnnxTests
{
    private static readonly long[] Shape2By2 = [2L, 2L];

    [Fact]
    public void CpuOnnxRunReturnsOwnedHostTensor()
    {
        string path = Path.Combine(
            Path.GetTempPath(),
            $"powertorch-identity-{Guid.NewGuid():N}.onnx");
        try
        {
            File.WriteAllBytes(path, CreateIdentityModel());
            using var model = OnnxModel.Open(path, useDirectML: false);
            using var input = TensorFactory.FromArray(
                [1.0f, 2.0f, 3.0f, 4.0f],
                [2, 2]);

            IReadOnlyDictionary<string, Tensor> outputs = model.Run(
                new Dictionary<string, Tensor>
                {
                    ["input"] = input,
                });
            using Tensor output = outputs["output"];

            Assert.True(output.IsHostResident);
            Assert.Equal([2L, 2L], output.Shape);
            Assert.Equal(
                input.AsSpan<float>().ToArray(),
                output.AsSpan<float>().ToArray());
            Assert.Equal("CPUExecutionProvider", model.Metadata.RequestedProvider);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CpuOnnxRunEnforcesAggregateInputBudget()
    {
        string path = Path.Combine(
            Path.GetTempPath(),
            $"powertorch-budget-{Guid.NewGuid():N}.onnx");
        try
        {
            File.WriteAllBytes(path, CreateIdentityModel());
            using var model = OnnxModel.Open(path, useDirectML: false);
            using var input = TensorFactory.FromArray(
                [1.0f, 2.0f, 3.0f, 4.0f],
                [2, 2]);

            Assert.Throws<PowerTorchException>(() => model.Run(
                new Dictionary<string, Tensor>
                {
                    ["input"] = input,
                },
                new OnnxRunOptions(MaximumInputBytes: 15)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CpuOnnxRunEnforcesAggregateOutputBudget()
    {
        string path = Path.Combine(
            Path.GetTempPath(),
            $"powertorch-output-budget-{Guid.NewGuid():N}.onnx");
        try
        {
            File.WriteAllBytes(path, CreateIdentityModel());
            using var model = OnnxModel.Open(path, useDirectML: false);
            using var input = TensorFactory.FromArray(
                [1.0f, 2.0f, 3.0f, 4.0f],
                [2, 2]);

            Assert.Throws<PowerTorchException>(() => model.Run(
                new Dictionary<string, Tensor>
                {
                    ["input"] = input,
                },
                new OnnxRunOptions(MaximumOutputBytes: 15)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task CpuCliRunUsesIsolatedTensorProtocol()
    {
        string repository = FindRepositoryRoot();
        string configuration =
#if DEBUG
            "Debug";
#else
            "Release";
#endif
        string cli = Path.Combine(
            repository,
            "src",
            "PowerTorch.Cli",
            "bin",
            configuration,
            "net11.0",
            "PowerTorch.Cli.dll");
        string path = Path.Combine(
            Path.GetTempPath(),
            $"powertorch-cli-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, CreateIdentityModel());
        try
        {
            var startInfo = new ProcessStartInfo("dotnet")
            {
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            startInfo.ArgumentList.Add(cli);
            startInfo.ArgumentList.Add("onnx-run");
            startInfo.ArgumentList.Add(path);
            startInfo.ArgumentList.Add("--cpu");
            using var process = Process.Start(startInfo) ??
                throw new InvalidOperationException("PowerTorch.Cli did not start.");
            Task<string> stdout = process.StandardOutput.ReadToEndAsync();
            Task<string> stderr = process.StandardError.ReadToEndAsync();
            float[] values = [1.0f, 2.0f, 3.0f, 4.0f];
            string request = JsonSerializer.Serialize(
                new
                {
                    inputs = new object[]
                    {
                        new
                        {
                            name = "input",
                            dataType = "Float32",
                            shape = Shape2By2,
                            dataBase64 = Convert.ToBase64String(
                                MemoryMarshal.AsBytes(values.AsSpan()).ToArray()),
                        },
                    },
                    maximumInputBytes = 16L,
                    maximumOutputBytes = 16L,
                });
            await process.StandardInput.WriteAsync(request);
            process.StandardInput.Close();
            await process.WaitForExitAsync();

            Assert.True(
                process.ExitCode == 0,
                await stderr);
            using var response = JsonDocument.Parse(await stdout);
            JsonElement output = response.RootElement
                .GetProperty("outputs")[0];
            Assert.Equal("output", output.GetProperty("name").GetString());
            Assert.Equal("Float32", output.GetProperty("dataType").GetString());
            Assert.Equal(
                [2L, 2L],
                output.GetProperty("shape")
                    .EnumerateArray()
                    .Select(item => item.GetInt64()));
            float[] actual = MemoryMarshal
                .Cast<byte, float>(
                    Convert.FromBase64String(
                        output.GetProperty("dataBase64").GetString()!)
                        .AsSpan())
                .ToArray();
            Assert.Equal(values, actual);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void DirectMLOnnxModelLoadsRealOcrDetector()
    {
        using var model = OnnxModel.Open(RealAsset.OcrDetectorOnnx(), useDirectML: true);
        var metadata = model.Metadata;

        Assert.True(metadata.DirectMLRequested);
        Assert.Equal("DmlExecutionProvider", metadata.RequestedProvider);
        Assert.NotEmpty(metadata.Inputs);
        Assert.NotEmpty(metadata.Outputs);
    }

    private static byte[] CreateIdentityModel()
    {
        using var model = new ProtoWriter();
        model.WriteInt(1, 9);
        model.WriteString(2, "PowerTorch.Tests");
        model.WriteMessage(
            7,
            graph =>
            {
                graph.WriteString(2, "identity");
                graph.WriteMessage(
                    1,
                    node =>
                    {
                        node.WriteString(1, "input");
                        node.WriteString(2, "output");
                        node.WriteString(3, "identity");
                        node.WriteString(4, "Identity");
                    });
                graph.WriteMessage(
                    11,
                    input => WriteTensorValueInfo(input, "input"));
                graph.WriteMessage(
                    12,
                    output => WriteTensorValueInfo(output, "output"));
            });
        model.WriteMessage(
            8,
            opset => opset.WriteInt(2, 13));
        return model.ToArray();
    }

    private static string FindRepositoryRoot()
    {
        string? directory = AppContext.BaseDirectory;
        while (directory is not null)
        {
            if (File.Exists(Path.Combine(directory, "PowerTorch.slnx")))
            {
                return directory;
            }
            directory = Directory.GetParent(directory)?.FullName;
        }
        throw new DirectoryNotFoundException(
            "PowerTorch.slnx was not found above the test output.");
    }

    private static void WriteTensorValueInfo(ProtoWriter writer, string name)
    {
        writer.WriteString(1, name);
        writer.WriteMessage(
            2,
            type => type.WriteMessage(
                1,
                tensor =>
                {
                    tensor.WriteInt(1, 1);
                    tensor.WriteMessage(
                        2,
                        shape =>
                        {
                            shape.WriteMessage(1, dimension => dimension.WriteInt(1, 2));
                            shape.WriteMessage(1, dimension => dimension.WriteInt(1, 2));
                        });
                }));
    }

    private sealed class ProtoWriter : IDisposable
    {
        private readonly MemoryStream _stream = new();

        public void WriteInt(int field, long value)
        {
            WriteVarint(field << 3);
            WriteVarint(value);
        }

        public void WriteString(int field, string value)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(value);
            WriteVarint((field << 3) | 2);
            WriteVarint(bytes.Length);
            _stream.Write(bytes);
        }

        public void WriteMessage(int field, Action<ProtoWriter> write)
        {
            using var nested = new ProtoWriter();
            write(nested);
            byte[] bytes = nested.ToArray();
            WriteVarint((field << 3) | 2);
            WriteVarint(bytes.Length);
            _stream.Write(bytes);
        }

        public byte[] ToArray() => _stream.ToArray();

        public void Dispose() => _stream.Dispose();

        private void WriteVarint(long value)
        {
            ulong remaining = checked((ulong)value);
            do
            {
                byte current = (byte)(remaining & 0x7f);
                remaining >>= 7;
                if (remaining != 0)
                {
                    current |= 0x80;
                }
                _stream.WriteByte(current);
            }
            while (remaining != 0);
        }
    }
}
