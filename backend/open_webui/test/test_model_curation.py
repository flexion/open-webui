"""Tests for Flexion model-list handling: provider icons and connection allow-lists.

Gateway (Bifrost) model ids look like 'bedrock/us.anthropic.claude-opus-4-6-v1' or
'anthropic/claude-sonnet-4-6'. The provider-icon lookup must see through the route
prefix, and a connection's model_ids allow-list must keep the gateway's own model
metadata and the allow-list's order.
"""

import pytest

from open_webui.routers.models import get_provider_from_model_id
from open_webui.routers.openai import curate_model_list


@pytest.mark.parametrize(
    'model_id, provider',
    [
        ('bedrock/claude-haiku-5-5', 'anthropic'),
        ('bedrock/us.anthropic.claude-opus-5-5', 'anthropic'),
        ('anthropic/claude-sonnet-5-5', 'anthropic'),
        ('bedrock/gpt-6.2-sol', 'openai'),
        ('bedrock/us.openai.gpt-6.2-sol', 'openai'),
        ('bedrock/us.xai.grok-4.7', 'xai'),
        ('bedrock/us.moonshotai.kimi-k3.1', 'moonshotai'),
        ('bedrock/moonshotai.kimi-k2.5', 'moonshot'),
        ('bedrock/zai.glm-5', 'zai'),
        ('bedrock/google.gemma-4-31b', 'google'),
        ('bedrock/mistral.mistral-large-3-675b-instruct', 'mistral'),
        # ids without a route keep working
        ('us.anthropic.claude-sonnet-4-6', 'anthropic'),
        ('gpt-4o', 'openai'),
    ],
)
def test_provider_is_found_behind_a_gateway_route(model_id, provider):
    assert get_provider_from_model_id(model_id) == provider


def test_every_gateway_provider_has_an_icon_mapping():
    import json
    import os

    import open_webui.routers.models as models

    cfg = json.load(open(os.path.join(models.STATIC_DIR, 'providers', 'providers.json')))
    for model_id in ['bedrock/us.moonshotai.kimi-k3.1', 'bedrock/us.xai.grok-4.7', 'bedrock/zai.glm-5']:
        assert models.get_provider_from_model_id(model_id) in cfg['providers']


def test_allow_list_keeps_gateway_metadata_and_allow_list_order():
    fetched = {
        'data': [
            {'id': 'a', 'name': 'Model A', 'context_length': 1000},
            {'id': 'b', 'name': 'Model B'},
            {'id': 'c', 'name': 'Model C'},
        ]
    }
    result = curate_model_list(fetched, ['c', 'a'], 3)
    assert [m['id'] for m in result['data']] == ['c', 'a']
    assert result['data'][1]['name'] == 'Model A'
    assert result['data'][1]['context_length'] == 1000


def test_allow_list_applies_display_names_without_mutating_the_fetched_list():
    fetched = {'data': [{'id': 'a', 'name': 'Us.vendor A 1 0'}, {'id': 'b', 'name': 'Model B'}]}
    result = curate_model_list(fetched, ['a', 'b', 'z'], 0, {'a': 'Model A 1.0', 'z': 'Zed'})
    assert [m['name'] for m in result['data']] == ['Model A 1.0', 'Model B', 'Zed']
    assert fetched['data'][0]['name'] == 'Us.vendor A 1 0'


def test_allow_list_falls_back_to_bare_entries():
    # id the gateway did not return, and an unreachable gateway (None)
    partial = curate_model_list({'data': [{'id': 'a', 'name': 'Model A'}]}, ['a', 'z'], 2)
    assert partial['data'][1] == {'id': 'z', 'name': 'z', 'owned_by': 'openai', 'openai': {'id': 'z'}, 'urlIdx': 2}
    offline = curate_model_list(None, ['x'], 0)
    assert [m['id'] for m in offline['data']] == ['x']


def test_allow_list_attaches_model_meta_as_info_meta():
    fetched = {'data': [{'id': 'a', 'name': 'Model A'}, {'id': 'b', 'name': 'Model B'}]}
    meta = {
        'a': {
            'description': 'Strong at tools',
            'capabilities': {'web_search': True},
            'defaultFeatureIds': ['web_search'],
            'system': 'not a meta key',
        },
        'z': {'description': 'Bare id'},
    }
    result = curate_model_list(fetched, ['a', 'b', 'z'], 0, None, meta)
    a, b, z = result['data']
    assert a['info'] == {
        'meta': {
            'description': 'Strong at tools',
            'capabilities': {'web_search': True},
            'defaultFeatureIds': ['web_search'],
        }
    }
    assert 'info' not in b
    assert z['info'] == {'meta': {'description': 'Bare id'}}


def test_model_meta_is_copied_not_shared():
    meta = {'a': {'defaultFeatureIds': ['web_search']}}
    result = curate_model_list({'data': [{'id': 'a'}]}, ['a'], 0, None, meta)
    result['data'][0]['info']['meta']['defaultFeatureIds'].append('code_interpreter')
    assert meta['a']['defaultFeatureIds'] == ['web_search']


def test_model_meta_ignores_malformed_entries():
    result = curate_model_list({'data': [{'id': 'a'}, {'id': 'b'}]}, ['a', 'b'], 0, None, {'a': 'oops', 'b': {}})
    assert all('info' not in model for model in result['data'])
    assert curate_model_list({'data': [{'id': 'a'}]}, ['a'], 0, None, ['not', 'a', 'dict'])['data'][0] == {'id': 'a'}
