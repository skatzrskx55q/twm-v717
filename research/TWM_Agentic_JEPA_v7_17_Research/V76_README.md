# TWM v7.6 Research

Экспериментальное нейросетевое разрешение конкуренции нескольких законов за **один атомарный переход**. Эта ветка не заменяет рабочие исследовательские v7.2 / v7.5.

- Основной код: `twm_v76/`.
- Три checkpoint: `checkpoints_v76/checkpoint_761.pt` — `checkpoint_763.pt`.
- Проверки: `results_v76/summary.json`, `results_v76/audit_*.json`, `results_v76/test_logs/`.
- Документация: `TWM_V76_Development_Report_RU.md`, `V76_LOCAL_DEVELOPMENT.md`.
- Запуск из корня архива: `PYTHONPATH=. python -m pytest -q tests/test_v76.py`.
- Важная граница: эталон разрешает правила только при разметке/оценке; в инференсе действует обученный селектор, но эффект записывается типизированным декодером.
