using System.Text.Json;
using Microsoft.ML.Tokenizers;

namespace PowerTorch.Vision;

public sealed class FlorenceTokenizer : IDisposable
{
    private const int BaseVocabularySize = 50265;
    private readonly BpeTokenizer _tokenizer;
    private readonly Dictionary<int, string> _idToToken;
    private bool _disposed;

    public FlorenceTokenizer(string tokenizerJsonPath)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(tokenizerJsonPath));
        JsonElement root = document.RootElement;
        JsonElement model = root.GetProperty("model");
        var vocabulary = model.GetProperty("vocab")
            .EnumerateObject()
            .Select(property => new KeyValuePair<string, int>(
                property.Name,
                property.Value.GetInt32()))
            .ToArray();
        string[] merges = model.GetProperty("merges")
            .EnumerateArray()
            .Select(item => item.GetString()!)
            .Where(item => item.Length > 0)
            .ToArray();
        var specialTokens = root.GetProperty("added_tokens")
            .EnumerateArray()
            .Select(item => new KeyValuePair<string, int>(
                item.GetProperty("content").GetString()!,
                item.GetProperty("id").GetInt32()))
            .Where(pair => pair.Value >= 0)
            .ToDictionary(
                pair => pair.Key,
                pair => pair.Value,
                StringComparer.Ordinal);

        AddOmniParserTokens(specialTokens);
        _tokenizer = BpeTokenizer.Create(new BpeOptions(vocabulary)
        {
            Merges = merges,
            SpecialTokens = specialTokens,
            UnknownToken = "<unk>",
            BeginningOfSentenceToken = "<s>",
            EndOfSentenceToken = "</s>",
            ByteLevel = true,
            PreTokenizer = RobertaPreTokenizer.Instance,
            FuseUnknownTokens = false,
        });
        _idToToken = specialTokens.ToDictionary(
            pair => pair.Value,
            pair => pair.Key);
        foreach (KeyValuePair<string, int> item in vocabulary)
        {
            _idToToken[item.Value] = item.Key;
        }
    }

    public IReadOnlyList<int> Encode(string text)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(text);
        return _tokenizer.EncodeToIds(
            text,
            considerPreTokenization: true,
            considerNormalization: true);
    }

    public string Decode(IEnumerable<int> ids, bool skipSpecialTokens = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int[] filtered = ids
            .Where(id => !skipSpecialTokens || !IsSpecial(id))
            .ToArray();
        return _tokenizer.Decode(filtered);
    }

    public static bool IsSpecial(int tokenId) =>
        tokenId is 0 or 1 or 2 or 3 or >= BaseVocabularySize;

    public void Dispose()
    {
        _disposed = true;
        GC.SuppressFinalize(this);
    }

    private static void AddOmniParserTokens(Dictionary<string, int> tokens)
    {
        int nextId = BaseVocabularySize;
        AddIfMissing("<od>");
        AddIfMissing("</od>");
        AddIfMissing("<ocr>");
        AddIfMissing("</ocr>");
        for (int index = 0; index < 1000; index++)
        {
            AddIfMissing($"<loc_{index}>");
        }
        string[] tail =
        [
            "<cap>", "</cap>",
            "<ncap>", "</ncap>",
            "<dcap>", "</dcap>",
            "<grounding>", "</grounding>",
            "<seg>", "</seg>",
            "<sep>",
            "<region_cap>", "</region_cap>",
            "<region_to_desciption>", "</region_to_desciption>",
            "<proposal>", "</proposal>",
            "<poly>", "</poly>",
            "<and>",
        ];
        foreach (string token in tail)
        {
            AddIfMissing(token);
        }
        int vocabularyEnd = tokens.Values.Max() + 1;
        if (vocabularyEnd != 51289)
        {
            throw new InvalidDataException(
                $"Florence tokenizer ends at vocabulary ID {vocabularyEnd}, expected 51289.");
        }

        void AddIfMissing(string token)
        {
            if (!tokens.ContainsKey(token))
            {
                tokens.Add(token, nextId++);
            }
        }
    }
}
