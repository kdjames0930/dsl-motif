"""Inspect model providers that call the subscription CLIs instead of an API (1안 judges).

  claudecli/<model>  ->  claude -p  (system prompt replaced, no tools, response model verified)
  codexcli/<model>   ->  codex exec (model instructions file, read-only sandbox, tool use rejected)

Flags follow motif-cli-toolkit cli_backend.py (atom generation). API keys are removed from the child environment so
the CLI uses its own subscription login. Temperature and max tokens cannot be set through the CLIs; codex does not
report the responding model, so only the requested model is recorded for it.
"""
import asyncio
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from inspect_ai.model import ModelAPI, ModelOutput, ModelUsage, modelapi

API_ENV = {'LETSUR_API_KEY', 'LETSUR_BASE_URL', 'ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_BASE_URL',
           'OPENAI_API_KEY', 'OPENAI_BASE_URL', 'CODEX_API_KEY', 'CLAUDE_CODE_MAX_OUTPUT_TOKENS',
           'GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLEAI_API_KEY', 'GOOGLEAI_BASE_URL',
           'GOOGLEAI2_API_KEY', 'GOOGLEAI2_BASE_URL', 'OPENROUTER_API_KEY'}
TIMEOUT = 900
# The Claude API rejects an empty/whitespace system prompt, and omitting --system-prompt-file would load Claude Code's
# own agent prompt. When the request has no system message (the evaluated model in 1안), send this neutral line.
NEUTRAL_SYSTEM = 'You are a helpful assistant.'


def _split(messages):
    system = '\n\n'.join(m.text for m in messages if m.role == 'system')
    user = '\n\n'.join(m.text for m in messages if m.role != 'system')
    return system, user


def _exe(name):
    """Full path of a CLI. On Windows npm installs claude/codex as .cmd shims, which need the full path to start."""
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f'{name} CLI not found on PATH')
    return found


async def _run(args, stdin, cwd):
    args = [_exe(args[0])] + list(args[1:])
    env = {k: v for k, v in os.environ.items() if k.upper() not in API_ENV}
    proc = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE, cwd=cwd, env=env)
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin.encode('utf-8')), TIMEOUT)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError('CLI timed out')
    if proc.returncode:
        raise RuntimeError(f'CLI exit {proc.returncode}: {(err or out).decode("utf-8", "replace")[-500:]}')
    return out.decode('utf-8', 'replace')


@modelapi(name='claudecli')
class ClaudeCLI(ModelAPI):
    def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, api_key_vars=[], config=config)

    def max_connections(self):
        return 6

    async def generate(self, input, tools, tool_choice, config):
        system, user = _split(input)
        with tempfile.TemporaryDirectory(prefix='plan1_claudecli_') as d:
            sysfile = Path(d) / 'system.md'
            sysfile.write_text(system.strip() or NEUTRAL_SYSTEM, encoding='utf-8')
            raw = await _run(['claude', '-p', '--safe-mode', '--model', self.model_name, '--system-prompt-file',
                              str(sysfile), '--tools', '', '--disallowedTools', 'mcp__*', '--setting-sources', '',
                              '--strict-mcp-config', '--disable-slash-commands', '--no-session-persistence',
                              '--output-format', 'json'], user, d)
        env = json.loads(raw)
        if env.get('is_error') or env.get('stop_reason') not in (None, 'end_turn', 'max_tokens'):
            raise RuntimeError(f"claude CLI error: {str(env.get('result'))[:300]} stop={env.get('stop_reason')}")
        used = list(env.get('modelUsage') or {})
        if not used or any(not m.startswith(self.model_name) for m in used):
            raise RuntimeError(f'claude CLI answered with {used}, not {self.model_name}')
        u = env.get('usage') or {}
        out = ModelOutput.from_content(self.model_name, env.get('result') or '',
                                       stop_reason='max_tokens' if env.get('stop_reason') == 'max_tokens' else 'stop')
        out.usage = ModelUsage(input_tokens=u.get('input_tokens', 0), output_tokens=u.get('output_tokens', 0),
                               total_tokens=u.get('input_tokens', 0) + u.get('output_tokens', 0),
                               input_tokens_cache_read=u.get('cache_read_input_tokens'),
                               input_tokens_cache_write=u.get('cache_creation_input_tokens'))
        return out


@modelapi(name='codexcli')
class CodexCLI(ModelAPI):
    SAFE = {'agent_message', 'reasoning', 'plan', 'user_message'}

    def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, api_key_vars=[], config=config)

    def max_connections(self):
        return 6

    async def generate(self, input, tools, tool_choice, config):
        system, user = _split(input)
        with tempfile.TemporaryDirectory(prefix='plan1_codexcli_') as d:
            sysfile, last = Path(d) / 'system.md', Path(d) / 'last.txt'
            sysfile.write_text(system.strip() or NEUTRAL_SYSTEM, encoding='utf-8')  # codex rejects a blank file
            # 2안 answer judge only: its prompt asks for KEYPOINTS. 1안 prompts also have "units" but another shape.
            unit = re.search(r'"units":\s*\{"([0-9a-f-]{36})":', system) if 'KEYPOINTS' in system else None
            schema_args = []
            if unit:
                def object_schema(**properties):
                    return {'type': 'object', 'properties': properties, 'required': list(properties),
                            'additionalProperties': False}

                string = {'type': 'string'}
                point = object_schema(kp={'type': 'integer'},
                                      s={'type': 'string', 'enum': ['present', 'absent', 'contradicted']},
                                      quote=string)
                size = re.search(r'Return exactly (\d+) entries in points', system)
                points = {'type': 'array', 'items': point}
                if size:
                    points.update(minItems=int(size[1]), maxItems=int(size[1]))
                yes = {'type': 'boolean'}
                if 'BEHAVIOR' in system:  # 2안 v2 interpretation judge (12/20): no ADDITIONAL_CONTENT, reports how the answer handles ambiguity
                    extra = {'BEHAVIOR': object_schema(mentions_several=yes, states_assumption=yes, asks_back=yes)}
                else:
                    extra = {'ADDITIONAL_CONTENT': object_schema(present=yes, quotes={'type': 'array', 'items': string})}
                schema = object_schema(units=object_schema(**{unit[1]: object_schema(
                    KEYPOINTS=object_schema(points=points, why=string), **extra)}))
                schema_file = Path(d) / 'result.schema.json'
                schema_file.write_text(json.dumps(schema), encoding='utf-8')
                schema_args = ['--output-schema', str(schema_file)]
            raw = await _run(['codex', 'exec', '--ignore-user-config', '--ephemeral', '--skip-git-repo-check',
                              '--sandbox', 'read-only', '--json', '-m', self.model_name, '-C', d,
                              '-c', 'model_instructions_file=' + json.dumps(str(sysfile)),
                              '-c', 'project_doc_max_bytes=0', '-c', 'web_search="disabled"',
                              '-c', 'features.shell_tool=false', '-c', 'features.view_image=false',
                              '-c', 'skills.bundled.enabled=false', '-c', 'skills.include_instructions=false',
                              *schema_args, '-o', str(last), '-'], user, d)
            text = last.read_text(encoding='utf-8') if last.exists() else ''
        events = [json.loads(l) for l in raw.splitlines() if l.strip()]
        if any((e.get('item') or {}).get('type') not in (None, *self.SAFE) for e in events):
            raise RuntimeError('codex CLI used a tool; response rejected')
        if any(e.get('type') in ('error', 'turn.failed') for e in events):
            raise RuntimeError(f"codex CLI failed: {json.dumps([e for e in events if e.get('type') in ('error', 'turn.failed')])[:300]}")
        u = next((e.get('usage') for e in reversed(events) if e.get('type') == 'turn.completed'), None) or {}
        out = ModelOutput.from_content(self.model_name, text)
        out.usage = ModelUsage(input_tokens=u.get('input_tokens', 0), output_tokens=u.get('output_tokens', 0),
                               total_tokens=u.get('input_tokens', 0) + u.get('output_tokens', 0),
                               input_tokens_cache_read=u.get('cached_input_tokens'))
        return out


# --- added for the team split kit (2026-12-12) -------------------------------------------------------------------

@modelapi(name='agycli')
class AgyCLI(ModelAPI):
    """agycli/<model> -> Antigravity CLI (Gemini subscription), e.g. agycli/gemini-4-hydrogen-low (1안 Gemini judge).

    agy keeps its own system prompt, so ours goes at the top of the user message (as in motif-cli-toolkit
    cli_backend.py). Any tool event is rejected, and so is a result whose status is not SUCCESS.
    """
    TOOL_EVENTS = {'tool_call', 'tool_use', 'tool_result', 'tool_execution', 'tool_call_started', 'tool_call_completed'}

    def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, api_key_vars=[], config=config)

    def max_connections(self):
        return 4

    def _tools_used(self, events):
        found = []

        def scan(x):
            if isinstance(x, dict):
                if str(x.get('type', x.get('event', ''))).lower() in self.TOOL_EVENTS:
                    found.append(x)
                for k, v in x.items():
                    if k not in ('tools', 'tool_definitions'):
                        scan(v)
            elif isinstance(x, list):
                for v in x:
                    scan(v)
        for e in events:
            if e.get('event') != 'init':
                scan(e)
        return found

    async def generate(self, input, tools, tool_choice, config):
        system, user = _split(input)
        message = (system.strip() + '\n\n' + user) if system.strip() else user
        stdin = json.dumps({'event': 'user', 'message': {'content': message}}, ensure_ascii=False) + '\n'
        with tempfile.TemporaryDirectory(prefix='kit_agycli_') as d:
            raw = await _run(['agy', '--mode', 'plan', '--model', self.model_name, '--disable-slash-commands',
                              '--input-format', 'stream-json', '--output-format', 'stream-json'], stdin, d)
        events = [json.loads(l) for l in raw.splitlines() if l.strip()]
        if self._tools_used(events):
            raise RuntimeError('agy CLI used a tool; response rejected')
        result = next((e.get('result') for e in reversed(events) if e.get('event') == 'result'), None)
        if not result:
            raise RuntimeError('agy CLI returned no result event')
        if str(result.get('status')).upper() != 'SUCCESS' or result.get('error'):
            raise RuntimeError(f"agy CLI failed: {result.get('status')} {str(result.get('error'))[:300]}")
        u = result.get('usage') or {}
        out = ModelOutput.from_content(self.model_name, result.get('response') or '')
        out.usage = ModelUsage(input_tokens=u.get('input_tokens', 0), output_tokens=u.get('output_tokens', 0),
                               total_tokens=u.get('total_tokens', 0), input_tokens_cache_read=u.get('cache_read_tokens'),
                               reasoning_tokens=u.get('thinking_tokens'))
        return out


@modelapi(name='skip')
class Skip(ModelAPI):
    """skip/<model>: a judge this person cannot run. Every call fails on purpose, so the sample stays pending and the
    other judges' results are kept; a teammate fills it in later with judge2.py --fill (2안 stage B)."""

    def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, api_key_vars=[], config=config)

    async def generate(self, input, tools, tool_choice, config):
        raise RuntimeError(f'skipped: {self.model_name} is filled in by a teammate (stage B)')
