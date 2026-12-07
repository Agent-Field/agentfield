import { afterEach, beforeEach, describe, it, expect } from 'vitest';
import { Agent } from '../src/agent/Agent.js';
import { AgentRouter } from '../src/router/AgentRouter.js';
import type { MemoryChangeEvent } from '../src/memory/MemoryInterface.js';

const originalAgentFieldServer = process.env.AGENTFIELD_SERVER;
const originalAgentFieldServerUrl = process.env.AGENTFIELD_SERVER_URL;

function restoreEnv(name: string, value: string | undefined): void {
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}

beforeEach(() => {
  delete process.env.AGENTFIELD_SERVER;
  delete process.env.AGENTFIELD_SERVER_URL;
});

afterEach(() => {
  restoreEnv('AGENTFIELD_SERVER', originalAgentFieldServer);
  restoreEnv('AGENTFIELD_SERVER_URL', originalAgentFieldServerUrl);
});

describe('Agent', () => {
  it('uses AGENTFIELD_SERVER for every control-plane client', () => {
    process.env.AGENTFIELD_SERVER = 'http://cp:9000/';

    const agent = new Agent({ nodeId: 'test-agent' });

    expect(agent.config.agentFieldUrl).toBe('http://cp:9000');
    expect((agent as any).agentFieldClient.http.defaults.baseURL).toBe('http://cp:9000');
  });

  it('prefers an explicit agentFieldUrl over the environment', () => {
    process.env.AGENTFIELD_SERVER = 'http://env:9000';

    const agent = new Agent({ nodeId: 'test-agent', agentFieldUrl: 'http://explicit:9001/' });

    expect(agent.config.agentFieldUrl).toBe('http://explicit:9001');
  });

  it('uses AGENTFIELD_SERVER_URL when AGENTFIELD_SERVER is unset', () => {
    process.env.AGENTFIELD_SERVER_URL = 'http://legacy-cp:9002/';

    const agent = new Agent({ nodeId: 'test-agent' });

    expect(agent.config.agentFieldUrl).toBe('http://legacy-cp:9002');
  });

  it('defaults the control-plane URL to localhost', () => {
    const agent = new Agent({ nodeId: 'test-agent' });

    expect(agent.config.agentFieldUrl).toBe('http://localhost:8080');
  });

  it('forwards apiKey to the DID client so /did/register authenticates', () => {
    const agent = new Agent({ nodeId: 'test-agent', apiKey: 'secret-key' });

    expect((agent as any).didClient.defaultHeaders['X-API-Key']).toBe('secret-key');
  });

  it('registers reasoners and skills directly', () => {
    const agent = new Agent({ nodeId: 'test-agent', devMode: true });
    agent.reasoner('hello', async () => ({ ok: true }));
    agent.skill('format', () => ({ upper: 'X' }));

    expect(agent.reasoners.all().map((r) => r.name)).toContain('hello');
    expect(agent.skills.all().map((s) => s.name)).toContain('format');
  });

  it('registers explicit realtime session definitions', () => {
    const agent = new Agent({ nodeId: 'support-agent', devMode: true });
    agent.session('voice', {
      provider: 'openai',
      transport: 'webrtc',
      model: 'gpt-realtime-2',
      modalities: ['audio', 'text'],
      voice: 'marin',
      tools: ['support.resolve_voice_turn']
    }, async () => ({}));

    expect(agent.sessionDefinitions()).toEqual([
      {
        name: 'voice',
        provider: 'openai',
        transport: 'webrtc',
        model: 'gpt-realtime-2',
        modalities: ['audio', 'text'],
        voice: 'marin',
        turn_detection: {
          type: 'server_vad', threshold: 0.5, prefix_padding_ms: 300,
          silence_duration_ms: 500, create_response: true, interrupt_response: true
        },
        tools: ['support.resolve_voice_turn'],
        tags: [],
        proposed_tags: [],
        approved_tags: [],
        metadata: {}
      }
    ]);
  });

  it('includes routers with prefixes', () => {
    const router = new AgentRouter({ prefix: 'simulation' });
    router.reasoner('run', async () => ({}));
    router.skill('format', () => ({}));

    const agent = new Agent({ nodeId: 'test-agent', devMode: true });
    agent.includeRouter(router);

    expect(agent.reasoners.all().map((r) => r.name)).toContain('simulation_run');
    expect(agent.skills.all().map((s) => s.name)).toContain('simulation_format');
  });

  it('calls local reasoner via agent.call when target matches node id', async () => {
    const agent = new Agent({ nodeId: 'local', devMode: true });
    agent.reasoner('echo', async (ctx) => ({ echo: ctx.input.msg }));

    const result = await agent.call('local.echo', { msg: 'hi' });
    expect(result).toEqual({ echo: 'hi' });
  });

  it('filters memory events by scope when dispatching watchers', () => {
    const agent = new Agent({ nodeId: 'watcher', devMode: true });
    const captured: MemoryChangeEvent[] = [];

    agent.watchMemory('order.*', (event) => captured.push(event), { scope: 'workflow' });
    agent.watchMemory('order.*', (event) => captured.push({ ...event, agentId: 'any' }));

    const event1: MemoryChangeEvent = {
      key: 'order.1',
      data: {},
      scope: 'workflow',
      scopeId: 'wf-1',
      timestamp: new Date().toISOString(),
      agentId: 'watcher'
    };
    const event2: MemoryChangeEvent = {
      ...event1,
      scope: 'session',
      scopeId: 's-1'
    };

    (agent as any).dispatchMemoryEvent(event1);
    (agent as any).dispatchMemoryEvent(event2);

    expect(captured.length).toBe(3);
    expect(captured[0].scope).toBe('workflow');
    expect(captured[1].scope).toBe('workflow');
    expect(captured[2].scope).toBe('session');
  });
});
