from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from kiwibro import tools
from kiwibro.llm import ChatResult
from test_backend import tool_call_result
from kiwibro.schedule import ScheduleRunner, ScheduleStorageError, ScheduleStore, next_after, parse_when

NOW = datetime(2027, 1, 4, 10, tzinfo=timezone.utc)  # Monday


@pytest.mark.parametrize(('text', 'kind', 'expected'), [
    ('IN 20 minutes', 'once', NOW + timedelta(minutes=20)),
    ('in 2 hours', 'once', NOW + timedelta(hours=2)),
    ('at 11:30', 'once', NOW.replace(hour=11, minute=30)),
    ('at 09:00', 'once', NOW.replace(hour=9) + timedelta(days=1)),
    ('2027-01-09 09:30', 'once', NOW.replace(day=9, hour=9, minute=30)),
    ('every 5 minutes', 'interval', NOW + timedelta(minutes=5)),
    ('every 2 hours', 'interval', NOW + timedelta(hours=2)),
    ('every day at 09:00', 'daily', NOW.replace(hour=9) + timedelta(days=1)),
    ('daily at 14:00', 'daily', NOW.replace(hour=14)),
    ('every Monday at 09:00', 'weekly', NOW.replace(hour=9) + timedelta(days=7)),
])
def test_parser_and_next_after(text, kind, expected):
    spec = parse_when(text, NOW)
    assert spec['kind'] == kind
    assert next_after(spec, NOW) == expected.timestamp()
    if kind == 'once':
        assert next_after(spec, expected) is None


def test_all_weekdays():
    for number, weekday in enumerate(('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday')):
        assert parse_when(f'every {weekday} at 09:00', NOW) == {'kind': 'weekly', 'weekday': number, 'time': '09:00'}


@pytest.mark.parametrize('text', ['tomorrow', 'in 0 minutes', 'every 4 minutes', 'every monday at 24:00',
                                  'at 9:00', 'daily', '2027-02-30 09:00', '2027-01-01 09:00', None])
def test_bad_times_include_examples(text):
    with pytest.raises(ValueError) as error:
        parse_when(text, NOW)
    for example in ('in 20 minutes', 'at 09:00', '2027-01-15 09:00', 'every 2 hours', 'every day at 09:00',
                    'daily at 09:00', 'every Monday at 09:00'):
        assert example in str(error.value)


def test_daily_and_weekly_keep_wall_time_at_dst():
    zone = ZoneInfo('America/New_York')
    now = datetime(2027, 3, 13, 9, tzinfo=zone)
    for text in ('daily at 09:00', 'every sunday at 09:00'):
        following = next_after(parse_when(text, now), now)
        assert following - now.timestamp() == 23 * 3600
        assert datetime.fromtimestamp(following, zone).hour == 9


def test_store_round_trip_and_limits(tmp_path):
    store = ScheduleStore(tmp_path)
    first = store.add('p' * 2000, 'every 5 minutes', NOW)
    assert ScheduleStore(tmp_path).list() == [first]
    assert store.set_enabled(first['id'], False, NOW)['enabled'] is False
    assert store.set_enabled(first['id'], True, NOW)['enabled'] is True
    with pytest.raises(ValueError, match='2,000'):
        store.add('p' * 2001, 'at 12:00', NOW)
    for i in range(49):
        store.add(f'prompt {i}', 'at 12:00', NOW)
    with pytest.raises(ValueError, match='50'):
        store.add('one too many', 'at 12:00', NOW)
    assert store.remove(first['id']) and not store.remove(first['id'])
    assert len(ScheduleStore(tmp_path).list()) == 49


@pytest.mark.parametrize('raw', ['{', '{}', '[{}]'])
def test_corruption_is_not_replaced(tmp_path, raw):
    store = ScheduleStore(tmp_path)
    store.path.write_text(raw)
    with pytest.raises(ScheduleStorageError, match='corrupt'):
        store.list()
    with pytest.raises(ScheduleStorageError, match='corrupt'):
        store.add('prompt', 'at 12:00', NOW)
    assert store.path.read_text() == raw


def test_runner_busy_once_and_missed_runs(tmp_path):
    store = ScheduleStore(tmp_path)
    old = store.add('old recurring', 'every 5 minutes', NOW - timedelta(days=2))
    old_once = store.add('old once', 'in 20 minutes', NOW - timedelta(days=2))
    recent = store.add('recent once', 'in 20 minutes', NOW - timedelta(hours=1))
    busy = True
    calls, notifications = [], []

    def run(entry):
        calls.append(entry['id'])
        return 'c_schedule', 'x' * 130 + '\nAnother line', 'ok'

    runner = ScheduleRunner(store, busy=lambda: busy, run_turn=run, notify=lambda *shown: notifications.append(shown), clock=lambda: NOW)
    assert not runner.tick() and calls == []
    busy = False
    assert runner.tick() and not runner.tick()
    assert calls == [recent['id']]
    assert notifications == [('Kiwibro', 'x' * 120)]
    entries = {entry['id']: entry for entry in store.list()}
    assert entries[old['id']]['last_status'] == 'skipped: Kiwibro was closed'
    assert entries[old['id']]['next_run'] == NOW.timestamp() + 300
    assert entries[old_once['id']]['enabled'] is False
    finished = entries[recent['id']]
    assert finished['last_status'] == 'ok' and finished['last_run'] == NOW.timestamp()
    assert finished['enabled'] is False and finished['next_run'] is None
    assert finished['conversation_id'] == 'c_schedule'


def test_scheduled_turn_refuses_approval_and_reuses_chat(env):
    env.settings_patch({'autonomy': 'supervised', 'tool_profile': 'full', 'permissions': {'write_file': 'ask'}})
    env.fake.stream_script = [
        tool_call_result('write_file', {'path': 'reminder.txt', 'content': 'test'}),
        ChatResult(content='I would have written the reminder.'),
        ChatResult(content='Second reply.'),
    ]
    entry = {'prompt': 'Leave me a reminder in a text file.', 'conversation_id': None}
    # If an approval ever gets reached, fail the test instead of waiting for the timeout.
    from unittest.mock import patch

    with patch.object(env.svc.agent, '_request_approval', side_effect=AssertionError('scheduled approval')) as ask:
        cid, reply, status = env.svc.agent.run_scheduled(entry)
        ask.assert_not_called()
    assert status == 'ok' and reply == 'I would have written the reminder.'
    assert not (env.workspace / 'reminder.txt').exists()
    assert 'This scheduled run cannot ask for approval; say what you would have done.' in str(env.fake.stream_calls[1])
    assert env.svc.db.get_conversation(cid)['title'] == 'Scheduled: ' + entry['prompt'][:40]
    assert env.svc.agent.run_scheduled({**entry, 'conversation_id': cid}) == (cid, 'Second reply.', 'ok')


def test_schedule_tool_add_and_bad_time(env):
    context = tools.ToolContext(env.svc.agent._workspace(None), env.svc.memory, env.svc.search, '')
    args = {'action': 'add', 'prompt': 'Call the dentist', 'when': 'tomorrow'}
    result = tools.execute_tool('schedule', tools.validate_args('schedule', args), context)
    assert not result.ok and 'in 20 minutes' in result.content
    args['when'] = 'in 20 minutes'
    result = tools.execute_tool('schedule', tools.validate_args('schedule', args), context)
    assert result.ok and result.content.endswith('Nothing more to do: tell the user when it will run.')
    assert env.svc.schedules.list() == [result.meta['schedule']]
    listed = tools.execute_tool('schedule', tools.validate_args('schedule', {'action': 'list'}), context)
    made = result.meta['schedule']
    assert listed.content.startswith(f"{made['id']}: once at ") and listed.content.endswith(': Call the dentist')
    assert '{' not in listed.content and 'next run ' in listed.content


def test_a_schedule_runs_in_the_chat_it_was_made_in_and_keeps_its_privacy(env):
    chat = env.svc.db.create_conversation(title='Plans', private=True)
    context = tools.ToolContext(env.svc.agent._workspace(None), env.svc.memory, env.svc.search, chat['id'])
    args = {'action': 'add', 'prompt': 'Say hello', 'when': 'in 20 minutes'}
    made = tools.execute_tool('schedule', tools.validate_args('schedule', args), context).meta['schedule']
    assert (made['conversation_id'], made['private']) == (chat['id'], True)
    assert env.svc.schedules.list() == [made]
    env.fake.stream_script = [ChatResult(content='Hello.'), ChatResult(content='Hello again.')]
    assert env.svc.agent.run_scheduled(made) == (chat['id'], 'Hello.', 'ok')
    # The chat is deleted: the next run gets a new chat, private like the one the prompt came from.
    env.svc.db.delete_conversation(chat['id'])
    cid, reply, status = env.svc.agent.run_scheduled(made)
    assert cid != chat['id'] and (reply, status) == ('Hello again.', 'ok')
    assert env.svc.db.get_conversation(cid)['private'] is True


def test_a_scheduled_run_cannot_plan_more_runs_even_when_the_tool_is_automatic(env):
    env.settings_patch({'tool_profile': 'full', 'permissions': {'schedule': 'auto'}})
    env.fake.stream_script = [
        tool_call_result('schedule', {'action': 'add', 'prompt': 'again', 'when': 'every 5 minutes'}),
        ChatResult(content='Done.'),
    ]
    _cid, reply, status = env.svc.agent.run_scheduled({'prompt': 'Tell me the time.', 'conversation_id': None})
    assert (reply, status) == ('Done.', 'ok') and env.svc.schedules.list() == []
    assert 'A scheduled run cannot change scheduled prompts' in str(env.fake.stream_calls[1])


def test_schedule_api(env):
    client = env.client
    assert client.get('/api/schedules').get_json() == {'schedules': []}
    entry = env.svc.schedules.add('Check the weather', 'daily at 09:00', NOW)
    assert client.get('/api/schedules').get_json()['schedules'] == [entry]
    url = f'/api/schedules/{entry["id"]}'
    assert client.patch(url, json={'enabled': 1}).status_code == 400
    assert client.patch(url, json={'enabled': False}).get_json()['schedule']['enabled'] is False
    assert client.patch(url, json={'enabled': True}).get_json()['schedule']['enabled'] is True
    assert client.delete(url).get_json() == {'ok': True}
    assert client.delete(url).status_code == 404
    assert client.patch(url, json={'enabled': False}).status_code == 404
    assert client.get('/api/schedules', headers={'Host': 'outside.test'}).status_code == 403
    env.svc.schedules.path.write_text('{')
    assert client.get('/api/schedules').get_json()['error']['code'] == 'schedule_storage'
