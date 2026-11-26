import json
import time
from langchain_core.messages import HumanMessage
from agent import app, logger
 
# ── Тест-кейси ──────────────────────────────────────────────────
test_cases = [
    {
        'id': 'TC-001',
        'query': 'Яка погода у Києві на 30.11.2026?',
        'expected': 'Інформація про погоду в Києві',
        'complexity': 'simple',
    },
    {
        'id': 'TC-002',
        'query': 'Порівняй погоду у Києві та Львові 30.11.2026 ?',
        'expected': 'Порівняння погоди двох міст',
        'complexity': 'medium',
    },
    {
        'id': 'TC-003',
        'query': 'Сплануй одяг на 2 дні у Одесі враховуючи погоду на 27.11.2026 та 28.11.2026 ?',
        'expected': 'Рекомендації щодо одягу на основі прогнозу',
        'complexity': 'complex',
    },
    {
        'id': 'TC-003',
        'query': '1. Яка відстань між Kyiv і Lviv? 2. Як погода у Lviv на 30.11.2026?',
        'expected': 'Відстань між Kyiv і Lviv та інформація про погоду у Львові',
        'complexity': 'complex',
    },
]
 
# ── Запуск тестів ────────────────────────────────────────────────
results = []
for tc in test_cases:
    print(f"Running {tc['id']}: {tc['query'][:50]}...")
    start = time.monotonic()
 
    try:

        result = app.invoke({
            'messages': [HumanMessage(content=tc['query'])],
            'step_count': 0,
        })

        logger.save('trajectory.json')

        actual = result['messages'][-1].content
        steps = result['step_count']
        status = 'success'
        # Зібрати tool calls (всередині try — result існує тільки тут)
        tool_calls = []
        for msg in result.get('messages', []):
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tc_call in msg.tool_calls:
                    tool_calls.append(tc_call.get('name', 'unknown'))
    except Exception as e:
        actual = f'Error: {e}'
        steps = -1
        status = 'error'
        tool_calls = []
 
    elapsed = (time.monotonic() - start) * 1000
 
    results.append({
        'test_id': tc['id'],
        'query': tc['query'],
        'expected': tc['expected'],
        'actual': actual[:500],
        'status': status,
        'steps': steps,
        'tool_calls': tool_calls,
        'elapsed_ms': int(elapsed),
        'complexity': tc['complexity'],
    })
 
# ── Зберегти результати ─────────────────────────────────────────
with open('test_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
 
print(f'Results saved: {len(results)} test cases')
for r in results:
    print(f"  {r['test_id']}: {r['status']} ({r['steps']} steps, {r['elapsed_ms']}ms)")
