# TWM v5.2 experimental release

Исследовательский релиз на основе неизменённого полного кода v5.1.

- Описание: `V52_LOCAL_DEVELOPMENT.md`
- Инференс и нейронная архитектура: `twm_v52/inference.py`, `twm_v52/model.py`
- Только обучающий эталон: `twm_v52/training_data.py`
- Обучение и измерения: `twm_v52/train.py`, `twm_v52/validation.py`, `results_v52/`
- Веса трёх запусков: `checkpoints/v52_*.pt`
- Демо: `python scripts/run_v52_here.py`
- Все тесты: `python -m pytest tests -q` (590 passed)

**Не путать:** исторические `RELEASE_MANIFEST.json` и `SHA256SUMS.txt` в корне относятся к оригинальному релизу **v5.1**, его исходники сохранены без изменений. Файл `SHA256SUMS_V52.txt` относится к **новым и изменённым компонентам v5.2**, а `V52_RELEASE_METADATA.json` — к новому исследовательскому релизу. Концептуальный манифест остаётся утверждённой редакцией 1.0.
