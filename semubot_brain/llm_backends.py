"""LLM backends used by the brain node. No ROS dependency, so they are unit-testable."""
import json

import requests


class BackendError(Exception):
    """Raised when a backend cannot produce a reply."""


class OpenAIChatBackend:
    """OpenAI-style /v1/chat/completions client (llama.cpp server or OpenAI)."""

    def __init__(self, base_url, model, api_key=None, max_tokens=256,
                 token_param='max_tokens', extra_body=None, timeout=60):
        self.url = base_url.rstrip('/') + '/v1/chat/completions'
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.token_param = token_param
        self.extra_body = extra_body or {}
        self.timeout = timeout
        self.last_usage = None  # Token counts of the last successful request

    def _request(self, system_prompt, messages, stream=False):
        body = {
            'model': self.model,
            'messages': [{'role': 'system', 'content': system_prompt}] + list(messages),
            self.token_param: self.max_tokens,
            **self.extra_body,
        }
        if stream:
            body['stream'] = True
            body['stream_options'] = {'include_usage': True}
        headers = {'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}
        self.last_usage = None
        try:
            response = requests.post(self.url, json=body, headers=headers, timeout=self.timeout,
                                     stream=stream)
        except requests.exceptions.RequestException as e:
            raise BackendError(f'{self.url}: {e}') from e
        if response.status_code != 200:
            raise BackendError(f'{self.url}: HTTP {response.status_code}: {response.text[:300]}')
        return response

    def _set_usage(self, usage):
        if usage:
            self.last_usage = {'input_tokens': usage.get('prompt_tokens', 0) or 0,
                               'output_tokens': usage.get('completion_tokens', 0) or 0}

    def reply(self, system_prompt, messages):
        response = self._request(system_prompt, messages)
        try:
            text = response.json()['choices'][0]['message']['content']
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise BackendError(f'{self.url}: unexpected response: {response.text[:300]}') from e
        if not isinstance(text, str) or not text.strip():
            raise BackendError(f'{self.url}: empty reply')
        self._set_usage(response.json().get('usage'))
        return text.strip()

    def stream(self, system_prompt, messages):
        """Yield the reply piece by piece as the server writes it; BackendError like reply()."""
        response = self._request(system_prompt, messages, stream=True)
        got_text = False
        try:
            for line in response.iter_lines():
                if isinstance(line, bytes):
                    line = line.decode('utf-8', 'replace')
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                try:
                    chunk = json.loads(data)
                except ValueError as e:
                    raise BackendError(f'{self.url}: unexpected stream chunk: {data[:300]}') from e
                self._set_usage(chunk.get('usage'))
                choices = chunk.get('choices') or []
                piece = (choices[0].get('delta') or {}).get('content') if choices else None
                if piece:
                    got_text = True
                    yield piece
        except requests.exceptions.RequestException as e:
            raise BackendError(f'{self.url}: {e}') from e
        if not got_text:
            raise BackendError(f'{self.url}: empty reply')


class ClaudeBackend:
    """Claude via the official Anthropic SDK."""

    def __init__(self, model, api_key, timeout=60, client=None):
        import anthropic
        self._anthropic = anthropic
        self.model = model
        self.client = client or anthropic.Anthropic(
            api_key=api_key, timeout=timeout, max_retries=1)
        self.last_usage = None  # Token counts of the last successful request

    def reply(self, system_prompt, messages):
        kwargs = {
            'model': self.model,
            'system': system_prompt,
            'messages': list(messages),
        }
        if self.model.startswith('claude-haiku'):
            # Haiku 4.5: no effort parameter, no server-side fallbacks.
            create = self.client.messages.create
            kwargs['max_tokens'] = 512
        else:
            # Current models think by default; low effort keeps voice replies fast.
            create = self.client.beta.messages.create
            kwargs.update(
                max_tokens=4096,
                output_config={'effort': 'low'},
                betas=['server-side-fallback-2026-07-01'],
                fallbacks='default',
            )
        self.last_usage = None
        try:
            response = create(**kwargs)
        except self._anthropic.APIError as e:
            raise BackendError(f'Claude API: {e}') from e
        # Billed even when the reply is refused or empty, so count it first.
        usage = getattr(response, 'usage', None)
        self.last_usage = {key: getattr(usage, key, 0) or 0 for key in (
            'input_tokens', 'output_tokens',
            'cache_creation_input_tokens', 'cache_read_input_tokens')}
        if response.stop_reason == 'refusal':
            raise BackendError('Claude API: request refused')
        text = ''.join(b.text for b in response.content if b.type == 'text').strip()
        if not text:
            raise BackendError(f'Claude API: empty reply (stop_reason={response.stop_reason})')
        return text
