# v7.13 Research — law graph joint effect scoring

Рабочая основа остаётся v7.11. Реализован графовый нейросетевой scorer набора законов; исследовательский перенос на новые порядки пока **не подтверждён**. Полный отчёт: `V713_LOCAL_DEVELOPMENT.md`.

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 python -m twm_v713.evaluate --checkpoint checkpoints_v713/checkpoint_831.pt --episodes 3 --out results_v713/reproduction.json
PYTHONPATH=. OMP_NUM_THREADS=1 pytest -q tests/test_v713.py
```

Ни `twm_v713/model.py`, ни `twm_v713/inference.py` не импортируют эталонные семантические переходы. Никаких программных исправлений состояний нет. Ограничения: до восьми предложений, бинарные эффекты, типизированные ресурсы, наследование исходных признаков, квадратичный граф/экспоненциальный декодер.
