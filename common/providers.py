"""Inspect model providers that call the subscription CLIs instead of an API.

  claudecli/<model>  ->  claude -p  (system prompt replaced, no tools, response model verified)
  codexcli/<model>   ->  codex exec (model instructions file, read-only sandbox, tool use rejected)
  agycli/<model>     ->  Antigravity CLI (Gemini subscription)

Flags follow the CLI backend used for atom generation. API keys are removed from the child environment so
the CLI uses its own subscription login. Temperature and max tokens cannot be set through the CLIs; codex does not
report the responding model, so only the requested model is recorded for it.

A CLI call takes one user message, so a follow-up turn resumes the CLI session of the turn before it. The solver wraps
a turn that has a follow-up in `keep_session`. Only those sessions are saved, in the CLI's own history folder
(~/.claude/projects, ~/.codex/sessions); other calls leave none. agycli cannot resume and rejects follow-up turns.
"""
import asyncio
import contextlib
import contextvars
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

from inspect_ai.model import ModelAPI, ModelOutput, ModelUsage, modelapi

API_ENV = {'LETSUR_API_KEY', 'LETSUR_BASE_URL', 'ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_BASE_URL',
           'OPENAI_API_KEY', 'OPENAI_BASE_URL', 'CODEX_API_KEY', 'CLAUDE_CODE_MAX_OUTPUT_TOKENS',
           'GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLEAI_API_KEY', 'GOOGLEAI_BASE_URL',
           'GOOGLEAI2_API_KEY', 'GOOGLEAI2_BASE_URL', 'OPENROUTER_API_KEY'}
TIMEOUT = 900
# The Claude API rejects an empty/whitespace system prompt, and omitting --system-prompt-file would load Claude Code's
# own agent prompt. When the request has no system message (the evaluated model in Track B), send this neutral line.
NEUTRAL_SYSTEM = 'You are a helpful assistant.'


_KEEP = contextvars.ContextVar('motif_keep_session', default=False)


@contextlib.contextmanager
def keep_session(keep=True):
    """CLI calls inside this block save their session, so that the next turn can resume it."""
    token = _KEEP.set(keep)
    try:
        yield
    finally:
        _KEEP.reset(token)


def _split(messages):
    """(system, history, user): history is every turn up to the last answer as [role, text], user is the new message."""
    system = '\n\n'.join(m.text for m in messages if m.role == 'system')
    chat = [[m.role, m.text] for m in messages if m.role != 'system']
    start = max((i for i, (role, _) in enumerate(chat, 1) if role == 'assistant'), default=0)
    return system, chat[:start], '\n\n'.join(text for _, text in chat[start:])


class _Sessions:
    """Saved CLI sessions of one model, looked up by the conversation so far."""

    def __init__(self):
        self._saved = {}

    @contextlib.contextmanager
    def turn(self, system, history, user):
        """One CLI call. Yields its work folder and the session ID to resume (None on a first turn); the caller sets
        `session` and `answer`. A resumed turn runs in the folder of its first turn, where the CLI looks the session up."""
        t = SimpleNamespace(folder=None, session=None, answer='')
        if history:
            saved = self._saved.get(json.dumps([system, history]))
            if not saved:
                raise RuntimeError('no saved CLI session for this conversation; ask it again from the first turn')
            t.folder, t.session = saved.pop()
        else:
            t.folder = tempfile.TemporaryDirectory(prefix='motif_cli_')
        keep = False
        try:
            yield t
            if _KEEP.get():
                if not t.session:
                    raise RuntimeError('the CLI reported no session ID, so the follow-up turn cannot be asked')
                key = json.dumps([system, history + [['user', user], ['assistant', t.answer]]])
                self._saved.setdefault(key, []).append((t.folder, t.session))
                keep = True
        finally:
            if not keep:
                t.folder.cleanup()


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
        self._sessions = _Sessions()

    def max_connections(self):
        return 6

    async def generate(self, input, tools, tool_choice, config):
        system, history, user = _split(input)
        with self._sessions.turn(system, history, user) as turn:
            d = turn.folder.name
            if turn.session:
                session_args = ['--resume', turn.session]
            elif _KEEP.get():
                turn.session = str(uuid.uuid4())
                session_args = ['--session-id', turn.session]
            else:
                session_args = ['--no-session-persistence']
            sysfile = Path(d) / 'system.md'
            sysfile.write_text(system.strip() or NEUTRAL_SYSTEM, encoding='utf-8')
            raw = await _run(['claude', '-p', '--safe-mode', '--model', self.model_name, '--system-prompt-file',
                              str(sysfile), '--tools', '', '--disallowedTools', 'mcp__*', '--setting-sources', '',
                              '--strict-mcp-config', '--disable-slash-commands', *session_args,
                              '--output-format', 'json'], user, d)
            env = json.loads(raw)
            if env.get('is_error') or env.get('stop_reason') not in (None, 'end_turn', 'max_tokens'):
                raise RuntimeError(f"claude CLI error: {str(env.get('result'))[:300]} stop={env.get('stop_reason')}")
            used = list(env.get('modelUsage') or {})
            if not used or any(not m.startswith(self.model_name) for m in used):
                raise RuntimeError(f'claude CLI answered with {used}, not {self.model_name}')
            turn.answer = env.get('result') or ''
        u = env.get('usage') or {}
        out = ModelOutput.from_content(self.model_name, turn.answer,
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
        self._sessions = _Sessions()

    def max_connections(self):
        return 6

    async def generate(self, input, tools, tool_choice, config):
        system, history, user = _split(input)
        with self._sessions.turn(system, history, user) as turn:
            d = turn.folder.name
            sysfile, last = Path(d) / 'system.md', Path(d) / 'last.txt'
            last.unlink(missing_ok=True)      # a resumed turn must not read the previous answer
            sysfile.write_text(system.strip() or NEUTRAL_SYSTEM, encoding='utf-8')  # codex rejects a blank file
            # Track A judges only: their prompts ask for KEYPOINTS. Track B prompts also have "units" but another shape.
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
                if 'BEHAVIOR' in system:  # Track A interpretation judge: no ADDITIONAL_CONTENT, reports how the answer handles ambiguity
                    extra = {'BEHAVIOR': object_schema(mentions_several=yes, states_assumption=yes, asks_back=yes)}
                else:
                    extra = {'ADDITIONAL_CONTENT': object_schema(present=yes, quotes={'type': 'array', 'items': string})}
                schema = object_schema(units=object_schema(**{unit[1]: object_schema(
                    KEYPOINTS=object_schema(points=points, why=string), **extra)}))
                schema_file = Path(d) / 'result.schema.json'
                schema_file.write_text(json.dumps(schema), encoding='utf-8')
                schema_args = ['--output-schema', str(schema_file)]
            resume_args = ['resume', turn.session] if turn.session else []
            save_args = [] if turn.session or _KEEP.get() else ['--ephemeral']
            raw = await _run(['codex', 'exec', '--ignore-user-config', *save_args, '--skip-git-repo-check',
                              '--sandbox', 'read-only', '--json', '-m', self.model_name, '-C', d,
                              '-c', 'model_instructions_file=' + json.dumps(str(sysfile)),
                              '-c', 'project_doc_max_bytes=0', '-c', 'web_search="disabled"',
                              '-c', 'features.shell_tool=false', '-c', 'features.view_image=false',
                              '-c', 'skills.bundled.enabled=false', '-c', 'skills.include_instructions=false',
                              *schema_args, '-o', str(last), *resume_args, '-'], user, d)
            text = turn.answer = last.read_text(encoding='utf-8') if last.exists() else ''
            events = [json.loads(l) for l in raw.splitlines() if l.strip()]
            if any((e.get('item') or {}).get('type') not in (None, *self.SAFE) for e in events):
                raise RuntimeError('codex CLI used a tool; response rejected')
            if any(e.get('type') in ('error', 'turn.failed') for e in events):
                raise RuntimeError(f"codex CLI failed: {json.dumps([e for e in events if e.get('type') in ('error', 'turn.failed')])[:300]}")
            turn.session = turn.session or next((e.get('thread_id') for e in events if e.get('type') == 'thread.started'), None)
        u = next((e.get('usage') for e in reversed(events) if e.get('type') == 'turn.completed'), None) or {}
        out = ModelOutput.from_content(self.model_name, text)
        out.usage = ModelUsage(input_tokens=u.get('input_tokens', 0), output_tokens=u.get('output_tokens', 0),
                               total_tokens=u.get('input_tokens', 0) + u.get('output_tokens', 0),
                               input_tokens_cache_read=u.get('cached_input_tokens'))
        return out


@modelapi(name='agycli')
class AgyCLI(ModelAPI):
    """agycli/<model> -> Antigravity CLI (Gemini subscription), e.g. agycli/gemini-4-hydrogen-low.

    agy keeps its own system prompt, so ours goes at the top of the user message (as in the atom-generation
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
        system, history, user = _split(input)
        if history:
            raise RuntimeError('agycli cannot continue a conversation; run two-turn items through an API provider')
        message = (system.strip() + '\n\n' + user) if system.strip() else user
        stdin = json.dumps({'event': 'user', 'message': {'content': message}}, ensure_ascii=False) + '\n'
        with tempfile.TemporaryDirectory(prefix='motif_agycli_') as d:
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
