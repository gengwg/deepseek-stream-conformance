use std::error::Error;
use std::io::{Read, Write, stdin, stdout};
use std::ops::Range;

use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
use deepseek_recipe::response::ProtocolResponse;
use deepseek_recipe::stream::{
    InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor,
};
use serde::Deserialize;
use serde::Serialize;
use tokenizers::Tokenizer;
use tokio_stream::StreamExt;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Protocol {
    ChatCompletions,
    Responses,
    Messages,
}

#[derive(Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
enum Transcript {
    Text(String),
    Tokens(Vec<u32>),
}

#[derive(Deserialize)]
struct Job {
    id: String,
    protocol: Protocol,
    request: serde_json::Value,
    transcript: Transcript,
    cuts: Vec<usize>,
    explicit_finish: bool,
    tokenizer_path: Option<String>,
}

fn parts(length: usize, cuts: &[usize]) -> Result<Vec<Range<usize>>, Box<dyn Error>> {
    let mut previous = 0;
    let mut ranges = Vec::new();
    for &cut in cuts {
        if cut <= previous || cut >= length {
            return Err(format!("invalid cuts {cuts:?} for source length {length}").into());
        }
        ranges.push(previous..cut);
        previous = cut;
    }
    ranges.push(previous..length);
    Ok(ranges)
}

fn tokenizer(job: &Job) -> Result<Option<Tokenizer>, Box<dyn Error>> {
    match job.tokenizer_path.as_deref() {
        Some(path) => {
            let tokenizer = Tokenizer::from_file(path)
                .map_err(|error| format!("load tokenizer {path}: {error}"))?;
            Ok(Some(tokenizer))
        }
        None => Ok(None),
    }
}

async fn run_for_protocol<R>(job: &Job) -> Result<String, Box<dyn Error>>
where
    R: ProtocolRequest + for<'de> Deserialize<'de>,
    <<R::Response as ProtocolResponse>::ChunkGenerator as deepseek_recipe::stream::ChunkGenerator>::Chunk:
        Serialize + Send,
{
    let request: R = serde_json::from_value(job.request.clone())?;
    let converted = request.convert(ConversionOptions::default())?;
    let generator = R::chunk_generator(&converted, job.id.clone(), "conformance".into());
    let processor = StreamProcessor::new(generator, converted.parsing_options);
    let processor = match tokenizer(job)? {
        Some(tokenizer) => processor.with_tokenizer(tokenizer),
        None => processor,
    };
    let mut inference = vec![InferenceChunk::Ready {
        system_fingerprint: None,
        prompt_usage: PromptUsage::default(),
    }];
    match &job.transcript {
        Transcript::Text(text) => {
            let characters: Vec<char> = text.chars().collect();
            for range in parts(characters.len(), &job.cuts)? {
                inference.push(InferenceChunk::Text {
                    content: characters[range].iter().collect(),
                    token_count: 1,
                });
            }
        }
        Transcript::Tokens(token_ids) => {
            if job.tokenizer_path.is_none() {
                return Err("token cases require tokenizer_path".into());
            }
            for range in parts(token_ids.len(), &job.cuts)? {
                inference.push(InferenceChunk::Tokens {
                    token_ids: token_ids[range].to_vec(),
                    logprobs: None,
                });
            }
        }
    }
    if job.explicit_finish {
        inference.push(InferenceChunk::Finish {
            finish_reason: InferenceFinishReason::Stop,
        });
    }

    let mut output = String::new();
    let mut chunks = std::pin::pin!(processor.into_protocol_stream(tokio_stream::iter(inference)));
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk?;
        if let Some(event_name) = R::Response::sse_event_name(&chunk) {
            output.push_str(&format!("event: {event_name}\n"));
        }
        output.push_str(&format!("data: {}\n\n", serde_json::to_string(&chunk)?));
    }
    if let Some(done) = R::Response::sse_done_data() {
        output.push_str(&format!("data: {done}\n\n"));
    }
    Ok(output)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut input = String::new();
    stdin().read_to_string(&mut input)?;
    let job: Job = serde_json::from_str(&input)?;
    let output = match job.protocol {
        Protocol::ChatCompletions => run_for_protocol::<ChatCompletionRequest>(&job).await?,
        Protocol::Responses => run_for_protocol::<ResponsesRequest>(&job).await?,
        Protocol::Messages => run_for_protocol::<MessagesRequest>(&job).await?,
    };
    stdout().write_all(output.as_bytes())?;
    Ok(())
}
