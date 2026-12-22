"""OpenRouter client for the open-answer judges, and the instruction given to the evaluated model."""
import json

import httpx

from scoring import judge_evidence

INSTRUCTIONS = (
    'Answer the question directly. For True/False and Yes/No return only the label. '
    'For multiple choice return only the letter. For open questions give a concise answer.'
)
# Output-token field per judge slot (OpenAI, Google, Anthropic), as each provider names it on OpenRouter.
JUDGE_TOKEN_FIELDS = ('max_completion_tokens', 'max_completion_tokens', 'max_tokens')
RETRYABLE = {'truncated_response', 'empty_response', 'JSONDecodeError', 'KeyError', 'ValueError', 'IndexError', 'TypeError'}


async def request_judge_once(client, endpoint, model, token_field, system, user, uid, n_kp, response):
    try:
        payload = {
            'model': model,
            token_field: 16000,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        }
        if model in {'gemini-3.8-flash', 'google/gemini-3.8-flash'}:
            payload['response_format'] = {'type': 'json_object'}
        result = await client.post(endpoint, json=payload)
        result.raise_for_status()
        data = result.json()
        choice = data['choices'][0]
        if choice.get('finish_reason') == 'length':
            return {'model': model, 'error': 'truncated_response'}
        raw = choice['message'].get('content')
        if not isinstance(raw, str) or not raw.strip():
            return {'model': model, 'error': 'empty_response'}
        try:
            evidence = judge_evidence(raw, uid, n_kp, response)
        except json.JSONDecodeError as error:
            return {'model': model, 'error': type(error).__name__, 'json_error_offset': error.pos, 'judge_output': raw}
        return {'model': model, 'response_model': data.get('model'), 'usage': data.get('usage'), **evidence}
    except httpx.HTTPStatusError as error:
        return {'model': model, 'error': f'HTTP {error.response.status_code}'}
    except (httpx.RequestError, KeyError, ValueError, IndexError, TypeError) as error:
        return {'model': model, 'error': type(error).__name__}


async def request_judge(client, endpoint, model, token_field, system, user, uid, n_kp, response):
    """One judge call through OpenRouter, retried once with a shorter-output instruction on bad output."""
    result = await request_judge_once(client, endpoint, model, token_field, system, user, uid, n_kp, response)
    if result.get('error') not in RETRYABLE:
        return result
    compact = system + (
        '\nThe previous output was incomplete or invalid JSON. Return the complete JSON object '
        'with every key point. Use an empty "why" and the shortest verbatim evidence for each vote.'
    )
    retry = await request_judge_once(client, endpoint, model, token_field, compact, user, uid, n_kp, response)
    return {**retry, 'first_attempt_error': result['error']}
