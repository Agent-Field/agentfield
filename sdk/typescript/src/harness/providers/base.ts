import type { RawResult } from '../types.js';

export interface HarnessProvider {
  execute(prompt: string, options: Record<string, unknown>): Promise<RawResult>;
}

// projectDir/project_dir is the canonical agent root; cwd is the Python-matching fallback.
export function resolveRoot(options: Record<string, unknown>): string | undefined {
  for (const value of [options.projectDir, options.project_dir, options.cwd]) {
    if (typeof value === 'string' && value.length > 0) {
      return value;
    }
  }
  return undefined;
}

// codex and gemini reject an argument that starts with `-` (a markdown bullet or
// `---` front matter in a system prompt, say). A leading newline keeps a prompt
// passed as an argument a plain value and means nothing to the model.
export function argvSafe(text: string): string {
  return text.startsWith('-') ? `\n${text}` : text;
}

export function taskInput(prompt: string, systemPrompt: unknown): string {
  return typeof systemPrompt === 'string' && systemPrompt.trim()
    ? `${systemPrompt.trim()}\n\nTask:\n${prompt}`
    : prompt;
}
