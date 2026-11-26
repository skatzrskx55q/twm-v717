# TWM v7.15 Research

Исследовательская ветка для обучения нейросетевых взаимодействий отдельных эффектов, пар и троек в полном наборе совместных изменений.

- Отчёт: `TWM_V715_Development_Report_RU.md`
- Машинные результаты: `TWM_V715_Results.json`
- Код: `twm_v715/`
- Checkpoint: `checkpoints_v715/`
- Аудиты и журналы: `results_v715/`
- Тесты: `tests/test_v715.py`

Из корня проекта:

```bash
PYTHONPATH=. python -m twm_v715.train --seed 851 --parent-path checkpoints_v714/checkpoint_842.pt --triples 1 --mode first_error --steps 70 --episodes 56
PYTHONPATH=. python -m twm_v715.evaluate --checkpoint checkpoints_v715/checkpoint_851.pt --seed 3650000 --episodes 3 --static-per-scenario 8 --out results_v715/reproduced_audit.json
PYTHONPATH=. pytest -q tests/test_v715.py
```

Результат v7.15 отрицательный по основной гипотезе переноса: устойчивого улучшения на незнакомых последовательностях не получено. Рабочая база остаётся v7.11.
