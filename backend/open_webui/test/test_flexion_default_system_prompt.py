"""Tests for the Flexion org-wide default system prompt (utils/flexion_defaults.py)."""

from types import SimpleNamespace

import pytest

from open_webui.utils import flexion_defaults


def stub(monkeypatch, default_params, own_system=None):
    async def config_get(key, default=None):
        assert key == 'models.default_params'
        return default_params

    async def get_model_by_id(model_id):
        if own_system is None:
            return None
        return SimpleNamespace(params=SimpleNamespace(model_dump=lambda: {'system': own_system}))

    monkeypatch.setattr(flexion_defaults.Config, 'get', config_get)
    monkeypatch.setattr(flexion_defaults.Models, 'get_model_by_id', get_model_by_id)


def body(*messages):
    return {'messages': [dict(m) for m in messages]}


USER = {'role': 'user', 'content': 'hi'}


@pytest.mark.asyncio
async def test_default_prompt_is_added_when_the_model_has_none(monkeypatch):
    stub(monkeypatch, {'system': 'Org prompt.'})
    result = await flexion_defaults.apply_default_system_prompt(body(USER), {'id': 'm'}, {}, None)
    assert result['messages'][0] == {'role': 'system', 'content': 'Org prompt.'}
    assert result['messages'][1] == USER


@pytest.mark.asyncio
async def test_default_prompt_goes_before_the_users_own(monkeypatch):
    stub(monkeypatch, {'system': 'Org prompt.'})
    result = await flexion_defaults.apply_default_system_prompt(
        body({'role': 'system', 'content': 'Be brief.'}, USER), {'id': 'm'}, {}, None
    )
    assert result['messages'][0]['content'] == 'Org prompt.\nBe brief.'


@pytest.mark.asyncio
async def test_workspace_model_prompt_wins(monkeypatch):
    stub(monkeypatch, {'system': 'Org prompt.'}, own_system='Model prompt.')
    result = await flexion_defaults.apply_default_system_prompt(body(USER), {'id': 'm'}, {}, None)
    assert result['messages'] == [USER]


@pytest.mark.asyncio
@pytest.mark.parametrize('params', [{}, None, {'system': ''}, {'system': '   '}, {'system': 42}, 'not a dict'])
async def test_no_default_prompt_changes_nothing(monkeypatch, params):
    stub(monkeypatch, params)
    result = await flexion_defaults.apply_default_system_prompt(body(USER), {'id': 'm'}, {}, None)
    assert result['messages'] == [USER]
