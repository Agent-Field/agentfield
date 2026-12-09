import {
  embed,
  embedMany,
  generateObject,
  generateText,
  streamText
} from 'ai';
import type { ModelMessage, UserContent } from 'ai';
import { createOpenAI } from '@ai-sdk/openai';
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createMistral } from '@ai-sdk/mistral';
import { createGroq } from '@ai-sdk/groq';
import { createXai } from '@ai-sdk/xai';
import { createDeepSeek } from '@ai-sdk/deepseek';
import { createCohere } from '@ai-sdk/cohere';
import type { z } from 'zod';
import type { ZodType as ZodV3Type } from 'zod/v3';
import type { AIConfig } from '../types/agent.js';
import { StatelessRateLimiter } from './RateLimiter.js';
import {
  isOpenRouterRequest,
  mergeOpenRouterAttributionHeaders,
} from './openrouterAttribution.js';
import { withOpenRouterUsageInclude } from './openrouterUsage.js';
import { ExecutionContext } from '../context/ExecutionContext.js';
import { routingProvider as classifyRoutingProvider } from '../usage/routingProvider.js';
import { extractCostFromRawBody, recordAiSdkUsage } from '../usage/aiUsage.js';
import {
  audioMediaType,
  guessUrlMimeType,
  type MultimodalContent,
} from './multimodal.js';
import { temperatureForModel } from './modelParams.js';

// zod 4 schemas, plus zod 3 schemas from apps that still pin zod 3.
export type ZodSchema<T> = z.ZodType<T, any> | ZodV3Type<T, any, any>;

/**
 * Attempts to repair malformed JSON text from model responses.
 * Handles common issues like markdown code blocks, trailing commas, etc.
 */
function repairJsonText(text: string): string | null {
  let cleaned = text.trim();

  // Remove markdown code blocks (```json ... ``` or ``` ... ```)
  const codeBlockMatch = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/);
  if (codeBlockMatch) {
    cleaned = codeBlockMatch[1].trim();
  }

  // Try to extract JSON object/array if there's extra text
  const jsonMatch = cleaned.match(/(\{[\s\S]*\}|\[[\s\S]*\])/);
  if (jsonMatch) {
    cleaned = jsonMatch[1];
  }

  // Remove trailing commas before } or ]
  cleaned = cleaned.replace(/,(\s*[}\]])/g, '$1');

  // Try to parse to verify it's valid
  try {
    JSON.parse(cleaned);
    return cleaned;
  } catch {
    return null;
  }
}

export interface AIRequestOptions {
  system?: string;
  schema?: ZodSchema<any>;
  model?: string;
  temperature?: number;
  maxTokens?: number;
  provider?: AIConfig['provider'];
  /**
   * Mode for structured output generation.
   * - 'auto': Let the provider choose (default in ai-sdk, uses tool calling)
   * - 'json': Use JSON mode (more compatible across providers/models)
   * - 'tool': Force tool calling mode
   */
  mode?: 'auto' | 'json' | 'tool';
  /** Additional image, audio, video, or file parts for the user message. */
  content?: MultimodalContent[];
}

export type AIStream = AsyncIterable<string>;

async function* textFromFullStream(
  parts: AsyncIterable<{ type: string; text?: string; error?: unknown; rawValue?: unknown }>,
  onRawChunk?: (rawValue: unknown) => void
): AsyncGenerator<string> {
  for await (const part of parts) {
    if (part.type === 'error') throw part.error;
    if (part.type === 'raw') onRawChunk?.(part.rawValue);
    if (part.type === 'text-delta' && part.text) yield part.text;
  }
}

export interface AIEmbeddingOptions {
  model?: string;
  provider?: AIConfig['provider'];
}

export class AIClient {
  private readonly config: AIConfig;
  private rateLimiter?: StatelessRateLimiter;

  constructor(config: AIConfig = {}) {
    this.config = {
      enableRateLimitRetry: true,
      rateLimitMaxRetries: 20,
      rateLimitBaseDelay: 1.0,
      rateLimitMaxDelay: 300.0,
      rateLimitJitterFactor: 0.25,
      rateLimitCircuitBreakerThreshold: 10,
      rateLimitCircuitBreakerTimeout: 300,
      ...config
    };
  }

  /** Prompt-template overrides configured on this agent, if any (issue #229). */
  get promptTemplates(): AIConfig['promptTemplates'] {
    return this.config.promptTemplates;
  }

  /** Generation defaults shared with the tool-calling path. */
  get generationDefaults(): Pick<AIRequestOptions, 'temperature' | 'maxTokens'> {
    return { temperature: this.config.temperature, maxTokens: this.config.maxTokens };
  }

  async generate<T>(prompt: string, options: AIRequestOptions & { schema: ZodSchema<T> }): Promise<T>;
  async generate(prompt: string, options?: AIRequestOptions): Promise<string>;
  async generate<T = any>(prompt: string, options: AIRequestOptions = {}): Promise<T | string> {
    const { provider, modelName, routingProvider } = this.resolveModelChoice(options);
    const model = this.buildModel(options);
    const requestPrompt = this.buildPrompt(prompt, options.content);
    const temperature = temperatureForModel(modelName, options.temperature ?? this.config.temperature);

    if (options.schema) {
      const schema = options.schema;
      const call = async () =>
        generateObject({
          model: model,
          prompt: requestPrompt,
          output: 'object',
          system: options.system,
          temperature,
          maxOutputTokens: options.maxTokens ?? this.config.maxTokens,
          schema,
          experimental_repairText: async ({ text }) => repairJsonText(text)
        });

      const response = await this.withRateLimitRetry(call);
      recordAiSdkUsage({ source: response, model: modelName, provider, routingProvider });
      return response.object as T;
    }

    const call = async () =>
      generateText({
        model: model,
        prompt: requestPrompt,
        system: options.system,
        temperature,
        maxOutputTokens: options.maxTokens ?? this.config.maxTokens
      });

    const response = await this.withRateLimitRetry(call);
    recordAiSdkUsage({ source: response, model: modelName, provider, routingProvider });
    return (response).text as string;
  }

  // Observe usage only after the caller consumes the stream. Merely creating
  // the stream must not start background consumption of an abandoned response.
  async stream(prompt: string, options: AIRequestOptions = {}): Promise<AIStream> {
    const { provider, modelName, routingProvider } = this.resolveModelChoice(options);
    const tracker = ExecutionContext.getCurrent()?.costTracker;
    const includeRawChunks =
      Boolean(tracker) && isOpenRouterRequest({ provider, model: modelName, baseUrl: this.config.baseUrl });
    const buildModel = () => this.buildModel(options);
    const requestPrompt = this.buildPrompt(prompt, options.content);
    const startStream = () =>
      streamText({
        model: buildModel(),
        prompt: requestPrompt,
        system: options.system,
        temperature: temperatureForModel(modelName, options.temperature ?? this.config.temperature),
        maxOutputTokens: options.maxTokens ?? this.config.maxTokens,
        ...(includeRawChunks ? { includeRawChunks: true } : {})
      });
    // Rate-limit errors surface while the stream is read. Retry only until the
    // first chunk has arrived, so a retry can never duplicate emitted output.
    const open = () =>
      this.withRateLimitRetry(async () => {
        // Created inside the retry wrapper so an open circuit breaker blocks
        // the request instead of firing it before the check.
        const result = startStream();
        let lastRawUsageBody: unknown;
        const onRawChunk = tracker
          ? (rawValue: unknown) => {
              if (extractCostFromRawBody(rawValue) !== null) {
                lastRawUsageBody = rawValue;
              }
            }
          : undefined;
        // streamText turns provider errors (e.g. 429) into `error` parts that
        // textStream silently drops, so read fullStream and rethrow them.
        const iterator = textFromFullStream(result.fullStream, onRawChunk)[Symbol.asyncIterator]();
        try {
          return { result, iterator, first: await iterator.next(), getRawUsageBody: () => lastRawUsageBody };
        } catch (error) {
          await iterator.return?.(undefined);
          throw error;
        }
      });
    return (async function* () {
      let completed = false;
      let iterator: AsyncIterator<string> | undefined;
      try {
        const opened = await open();
        iterator = opened.iterator;
        let step = opened.first;
        while (!step.done) {
          yield step.value;
          step = await iterator.next();
        }
        if (tracker) {
          try {
            const usage = await opened.result.totalUsage;
            const rawUsageBody = opened.getRawUsageBody();
            if (usage) {
              recordAiSdkUsage({
                source:
                  rawUsageBody !== undefined
                    ? { totalUsage: usage, response: { body: rawUsageBody } }
                    : { totalUsage: usage },
                model: modelName,
                provider,
                routingProvider,
                tracker
              });
            } else {
              tracker.record({ model: modelName, provider, routingProvider, usageStatus: 'missing' });
            }
          } catch {
            tracker.record({ model: modelName, provider, routingProvider, usageStatus: 'missing' });
          }
        }
        completed = true;
      } finally {
        if (!completed) {
          await iterator?.return?.();
          tracker?.record({ model: modelName, provider, routingProvider, usageStatus: 'missing' });
        }
      }
    })();
  }

  async embed(value: string, options: AIEmbeddingOptions = {}) {
    const model = this.buildEmbeddingModel(options);
    const result = await this.withRateLimitRetry(() =>
      embed({
        model: model,
        value
      })
    );
    return (result).embedding as number[];
  }

  async embedMany(values: string[], options: AIEmbeddingOptions = {}) {
    const model = this.buildEmbeddingModel(options);
    const result = await this.withRateLimitRetry(() =>
      embedMany({
        model: model,
        values
      })
    );
    return (result).embeddings as number[][];
  }

  /**
   * Build and return the AI model instance for a given set of options.
   * Exposed for use by the tool-calling loop.
   */
  getModel(options: AIRequestOptions = {}) {
    return this.buildModel(options);
  }

  /**
   * Resolve the effective provider/model pair for a request without building
   * the model. Used by usage tracking to attribute token/cost entries to the
   * model actually called.
   */
  resolveModelChoice(options: AIRequestOptions = {}): {
    provider: NonNullable<AIConfig['provider']>;
    modelName: string;
    routingProvider: string;
  } {
    return {
      provider: options.provider ?? this.config.provider ?? 'openai',
      modelName: options.model ?? this.config.model ?? 'gpt-4o',
      routingProvider: classifyRoutingProvider(options.provider ?? this.config.provider ?? 'openai', this.config.baseUrl)
    };
  }

  private buildModel(options: AIRequestOptions) {
    const { provider, modelName } = this.resolveModelChoice(options);
    const openRouterHeaders = this.openRouterHeaders(provider, modelName);

    switch (provider) {
      case 'anthropic': {
        const anthropic = createAnthropic({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return anthropic(modelName);
      }

      case 'google': {
        const google = createGoogleGenerativeAI({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return google(modelName);
      }

      case 'mistral': {
        const mistral = createMistral({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return mistral(modelName);
      }

      case 'groq': {
        const groq = createGroq({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return groq(modelName);
      }

      case 'xai': {
        const xai = createXai({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return xai(modelName);
      }

      case 'deepseek': {
        const deepseek = createDeepSeek({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return deepseek(modelName);
      }

      case 'cohere': {
        const cohere = createCohere({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return cohere(modelName);
      }

      case 'openrouter': {
        // OpenRouter is OpenAI-compatible but doesn't support Responses API.
        // The custom fetch opts requests into OpenRouter usage accounting so
        // responses carry the native cost figure for usage tracking.
        const openrouter = createOpenAI({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl ?? 'https://openrouter.ai/api/v1',
          headers: openRouterHeaders,
          fetch: withOpenRouterUsageInclude() as any,
        });
        return openrouter.chat(modelName);
      }

      case 'ollama': {
        // Ollama is OpenAI-compatible but doesn't support Responses API
        const ollama = createOpenAI({
          apiKey: this.config.apiKey ?? 'ollama', // Ollama doesn't need real key
          baseURL: this.config.baseUrl ?? 'http://localhost:11434/v1'
        });
        return ollama.chat(modelName);
      }

      case 'openai':
      default: {
        // openRouterHeaders is only set when this request is actually bound
        // for OpenRouter (e.g. openrouter baseUrl through the openai
        // provider) — opt those into usage accounting too.
        const openai = createOpenAI({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl,
          ...(openRouterHeaders
            ? { headers: openRouterHeaders, fetch: withOpenRouterUsageInclude() as any }
            : {})
        });
        return openai(modelName);
      }
    }
  }

  private buildPrompt(prompt: string, content?: MultimodalContent[]): string | ModelMessage[] {
    if (!content?.length) return prompt;

    const messageContent: Exclude<UserContent, string> = [
      { type: 'text', text: prompt },
      ...content.map((part) => {
        if (part.type === 'text') return { type: 'text' as const, text: part.text };
        if (part.type === 'image_url') return { type: 'image' as const, image: part.imageUrl.url };
        if (part.type === 'video_url') {
          return {
            type: 'file' as const,
            data: part.videoUrl.url,
            mediaType: guessUrlMimeType(part.videoUrl.url) ?? 'video/mp4',
          };
        }
        if (part.type === 'input_audio') {
          return {
            type: 'file' as const,
            data: part.audio.data,
            mediaType: audioMediaType(part.audio.format),
          };
        }
        return {
          type: 'file' as const,
          data: part.file.url,
          mediaType: part.file.mimeType ?? guessUrlMimeType(part.file.url) ?? 'application/octet-stream',
        };
      })
    ];
    const messages: ModelMessage[] = [{
      role: 'user' as const,
      content: messageContent
    }];
    return messages;
  }

  private buildEmbeddingModel(options: AIEmbeddingOptions) {
    const provider = options.provider ?? this.config.provider ?? 'openai';
    const modelName = options.model ?? this.config.embeddingModel ?? 'text-embedding-3-small';
    const openRouterHeaders = this.openRouterHeaders(provider, modelName);

    // Providers without embedding support
    const noEmbeddingProviders = ['anthropic', 'xai', 'deepseek', 'groq'];
    if (noEmbeddingProviders.includes(provider)) {
      throw new Error(`Embedding generation is not supported for ${provider} provider`);
    }

    switch (provider) {
      case 'google': {
        const google = createGoogleGenerativeAI({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return google.textEmbeddingModel(modelName);
      }

      case 'mistral': {
        const mistral = createMistral({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return mistral.textEmbeddingModel(modelName);
      }

      case 'cohere': {
        const cohere = createCohere({
          apiKey: this.config.apiKey,
          baseURL: this.config.baseUrl
        });
        return cohere.textEmbeddingModel(modelName);
      }

      case 'openai':
      case 'openrouter':
      case 'ollama':
      default: {
        const openai = createOpenAI({
          apiKey: this.config.apiKey ?? (provider === 'ollama' ? 'ollama' : undefined),
          baseURL:
            this.config.baseUrl ??
            (provider === 'openrouter'
              ? 'https://openrouter.ai/api/v1'
              : provider === 'ollama'
                ? 'http://localhost:11434/v1'
                : undefined),
          ...(openRouterHeaders ? { headers: openRouterHeaders } : {})
        });
        return openai.embedding(modelName);
      }
    }
  }

  private openRouterHeaders(provider: AIConfig['provider'], model: string): Record<string, string> | undefined {
    if (!isOpenRouterRequest({ provider, model, baseUrl: this.config.baseUrl })) {
      return undefined;
    }
    return mergeOpenRouterAttributionHeaders(this.config.openRouterHeaders, {
      siteUrl: this.config.openRouterSiteUrl,
      appName: this.config.openRouterAppName,
    });
  }

  private getRateLimiter() {
    if (!this.rateLimiter) {
      this.rateLimiter = new StatelessRateLimiter({
        maxRetries: this.config.rateLimitMaxRetries,
        baseDelay: this.config.rateLimitBaseDelay,
        maxDelay: this.config.rateLimitMaxDelay,
        jitterFactor: this.config.rateLimitJitterFactor,
        circuitBreakerThreshold: this.config.rateLimitCircuitBreakerThreshold,
        circuitBreakerTimeout: this.config.rateLimitCircuitBreakerTimeout
      });
    }
    return this.rateLimiter;
  }

  private withRateLimitRetry<T>(fn: () => Promise<T>): Promise<T> {
    if (this.config.enableRateLimitRetry === false) {
      return fn();
    }
    return this.getRateLimiter().executeWithRetry(fn);
  }
}
