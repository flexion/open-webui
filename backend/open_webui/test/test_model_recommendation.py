"""Tests for the Flexion model recommendation endpoint (Model Helper).

ModelHelperModal.svelte calls generateModelRecommendation, which posts to
/api/v1/system_model/model_recommendation/completions. The endpoint lived in
routers/tasks.py up to v0.11.x and moved to routers/system_model.py in the
v0.14.0 sync. These tests pin the contract the modal relies on: the request
shape is turned into a single non-streaming chat completion whose prompt lists
the available models and the user's task, and unknown models 404.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from open_webui.routers import system_model
from open_webui.utils.auth import get_verified_user

URL = '/api/v1/system_model/model_recommendation/completions'

MODELS = {
    'gpt-4o': {'id': 'gpt-4o', 'name': 'GPT-4o'},
    'coder': {'id': 'coder', 'name': 'Coder'},
}


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(system_model.router, prefix='/api/v1/system_model')
    user = SimpleNamespace(id='u1', email='user@example.com', role='user', name='User')
    app.dependency_overrides[get_verified_user] = lambda: user
    return TestClient(app)


def _patches(completion):
    async def passthrough_inlet(request, payload, user, models):
        return payload

    return [
        patch.object(system_model, 'add_tether_model', AsyncMock(return_value=MODELS)),
        patch.object(
            system_model,
            'get_system_model_generation_config',
            AsyncMock(return_value=('gpt-4o', {})),
        ),
        patch.object(system_model, 'process_pipeline_inlet_filter', side_effect=passthrough_inlet),
        patch.object(system_model, 'generate_chat_completion', completion),
    ]


def _body(model='gpt-4o'):
    return {
        'model': model,
        'task_description': 'write a python script',
        'available_models': [
            {'id': 'gpt-4o', 'name': 'GPT-4o', 'description': 'general'},
            {'id': 'coder', 'name': 'Coder', 'type': 'custom_model_or_pipe'},
        ],
    }


def test_model_recommendation_calls_chat_completion(client):
    completion = AsyncMock(
        return_value={
            'choices': [{'message': {'content': '{"recommendations":[{"model_id":"coder","reason":"code"}]}'}}]
        }
    )
    ps = _patches(completion)
    for p in ps:
        p.start()
    try:
        res = client.post(URL, json=_body())
    finally:
        for p in ps:
            p.stop()

    assert res.status_code == 200
    assert res.json()['choices'][0]['message']['content'].startswith('{"recommendations"')

    completion.assert_awaited_once()
    payload = completion.await_args.kwargs['form_data']
    assert payload['model'] == 'gpt-4o'
    assert payload['stream'] is False
    assert payload['metadata']['task'] == 'model_recommendation'
    prompt = payload['messages'][0]['content']
    assert 'write a python script' in prompt
    assert 'ID: gpt-4o, name: GPT-4o, description: general' in prompt
    assert 'ID: coder, name: Coder, type: custom_model_or_pipe' in prompt
    assert '{{' not in prompt


def test_model_recommendation_unknown_model_404(client):
    completion = AsyncMock()
    ps = _patches(completion)
    for p in ps:
        p.start()
    try:
        res = client.post(URL, json=_body(model='does-not-exist'))
    finally:
        for p in ps:
            p.stop()

    assert res.status_code == 404
    completion.assert_not_awaited()


def test_model_recommendation_completion_error_is_400(client):
    completion = AsyncMock(side_effect=RuntimeError('upstream secret detail'))
    ps = _patches(completion)
    for p in ps:
        p.start()
    try:
        res = client.post(URL, json=_body())
    finally:
        for p in ps:
            p.stop()

    assert res.status_code == 400
    assert 'secret' not in res.text
