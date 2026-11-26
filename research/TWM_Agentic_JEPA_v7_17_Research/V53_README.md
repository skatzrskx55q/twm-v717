# TWM v5.3 — research release

**Эксперимент:** нейросетевая адресация добавлений/удалений фактов, без выдачи готовых адресов эффектов из синтаксического кода.

- Утверждённая цель: `TWM_MANIFEST_CONCEPT_v1.0_RU(1).md` — не менялась.
- Полный разбор: `V53_LOCAL_DEVELOPMENT.md`.
- Новый инференс: `twm_v53/inference.py` + `twm_v53/model.py`.
- Обучение/метрики: `twm_v53/train.py`, `twm_v53/stress.py`, `twm_v53/validation.py`, `results_v53/`.
- Веса основного прогона: `checkpoints/v53_address_selector.pt` (seed53).
- Второй прогон: `checkpoints/v53_mixed_seed54.pt`.
- Демонстрация без эталонного движка: `python scripts/run_v53_here.py`.
- Полные тесты: `python -m pytest tests -q` (604 passed).

**Ограничение:** предъявлены только структурированные правила, кандидаты ограничены заявленными сигнатурами и участниками действия. Результаты — на синтетических задачах, не доказательство полной концепции TWM.

`RELEASE_MANIFEST.json`, `SHA256SUMS.txt` и `SHA256SUMS_V52.txt` оставлены как исторические документы оригинальных релизов. Для добавлений v5.3 используются `V53_RELEASE_METADATA.json` и `SHA256SUMS_V53.txt`.
