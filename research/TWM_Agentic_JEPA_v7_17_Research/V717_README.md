# TWM v7.17 Research

Исследовательский опыт по графу зависимостей между эффектами. См. `TWM_V717_Development_Report_RU.md` и `TWM_V717_Results.json`.

## Установка и повторение

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pip install torch pytest
pytest -q tests/test_v717.py
python -m twm_v717.evaluate --seed 9171000 --episodes 5 --statics 12 --out results_v717/reproduced_A.json
```

Оценочные функции `reference_joint` и `reference_transition` доступны только в обучении и оценке. В инференсе они не вызываются. Числовые эффекты остаются типизированной инфраструктурой, а не усвоенной арифметикой.

**Статус:** улучшение переноса не подтверждено; рабочие веса v7.11 сохранены. Все предыдущие артефакты и отрицательные результаты остаются в релизе.
