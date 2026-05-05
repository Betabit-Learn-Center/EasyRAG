using Azure;
using Azure.AI.OpenAI;

// ==========================
// CONFIG
// ==========================
var endpoint = "INSERT FOUNDRY ENDPOINT HERE";
var apiKey = "INSERT FOUNDRY API KEY HERE";

var client = new AzureOpenAIClient(
    new Uri(endpoint),
    new AzureKeyCredential(apiKey)
);

// Models
var chatDeployment = "gpt-4.1";
var embeddingDeployment = "text-embedding-3-small";

// ==========================
// SIMPLE KNOWLEDGE BASE
// ==========================
var documents = new List<string>
{
    "RAG combines retrieval and generation to improve AI answers.",
    "Embeddings convert text into numeric vectors for similarity search.",
    "Vector databases store embeddings and enable semantic search.",
    "Azure AI Search supports vector search for enterprise RAG systems.",
    "Semantic Kernel is a .NET library for building AI orchestration apps."
};

// ==========================
// EMBEDDINGS
// ==========================
async Task<float[]> GetEmbedding(string text)
{
    var embeddingClient = client.GetEmbeddingClient(embeddingDeployment);
    var result = await embeddingClient.GenerateEmbeddingAsync(text);
    return result.Value.ToFloats().ToArray();
}

// Precompute embeddings
var docEmbeddings = new List<(string doc, float[] vector)>();

foreach (var doc in documents)
{
    var vector = await GetEmbedding(doc);
    docEmbeddings.Add((doc, vector));
}

// ==========================
// COSINE SIMILARITY
// ==========================
float CosineSimilarity(float[] a, float[] b)
{
    float dot = 0, magA = 0, magB = 0;

    for (int i = 0; i < a.Length; i++)
    {
        dot += a[i] * b[i];
        magA += a[i] * a[i];
        magB += b[i] * b[i];
    }

    return dot / (MathF.Sqrt(magA) * MathF.Sqrt(magB));
}

// ==========================
// RETRIEVAL
// ==========================
async Task<string> Retrieve(string query)
{
    var queryVector = await GetEmbedding(query);

    var best = docEmbeddings
        .Select(d => new
        {
            Text = d.doc,
            Score = CosineSimilarity(queryVector, d.vector)
        })
        .OrderByDescending(x => x.Score)
        .First();

    return best.Text;
}

// ==========================
// GENERATION
// ==========================
async Task<string> AskLLM(string question, string context)
{
    var chatClient = client.GetChatClient(chatDeployment);

    var prompt = $"""
    You are a helpful assistant.

    Use ONLY the context below to answer.

    Context:
    {context}

    Question:
    {question}
    """;

    var response = await chatClient.CompleteChatAsync(prompt);
    return response.Value.Content[0].Text;
}

// ==========================
// RAG PIPELINE
// ==========================
Console.WriteLine("Ask a question:");
var question = Console.ReadLine();

var context = await Retrieve(question!);
var answer = await AskLLM(question!, context);

Console.WriteLine("\n--- CONTEXT USED ---");
Console.WriteLine(context);

Console.WriteLine("\n--- ANSWER ---");
Console.WriteLine(answer);