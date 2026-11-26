# Архитектура TWM: проверяемая модернизация Agentic-JEPA

## 1. Что подтверждается первоисточником

Оригинал `https://github.com/franfj/agentic-jepa`:

```text
Text state → LLM StateEncoder → h_t ─┐
                                     ├→ Transformer Predictor → h_(t+1)
Text action → LLM ActionEncoder → a_t┘
Next state → EMA target encoder → latent target
Planner → cosine similarity with goal latent
```

Первичный код: `src/model.py`, сущности `AgenticJEPAModel`, `StateEncoder`,
`ActionEncoder`, `JEPAPredictor`; опубликованная работа
«Agentic-JEPA: A Self-Supervised World Model for Planning in Text-Based Agent
Environments» (2026), DOI `10.5281/zenodo.20237490`.

## 2. Что является НОВОЙ гипотезой TWM, а не готовым Agentic-JEPA

```text
World(entities, facts, rules)   Action(verb, typed object references)
           │                              │
           ├────────────┬─────────────────┤
           │            │                 │
  online StateEncoder   │     Action-conditioned fact/rule tokens
   (no entity IDs)      │                 │
           │            ├─> Transformer (no positional IDs)
           │            │                 ├── validity logit
           │            │                 ├── candidate delta logits
           │            │                 └── transition context
           └──────┬─────┴─────────────────────┘
                  │
         JEPA latent Predictor ──cosine── EMA Target StateEncoder(next world)

Predicted validity + predicted candidate ADD / REMOVE / KEEP
           │
           └→ new World facts → feed back into MODEL on following step
```

**Никакая функция TWM `model.py` не импортирует oracle**, и в режиме предсказания
оракул/эталонные промежуточные состояния не подаются модели.

## 3. Формальные входы

`World = {entities: entity_id -> type_name, facts: set[Atom], rules: action -> Rule}`

`Atom = (predicate_name, tuple[entity_id, ...])`;
в прототипе поддерживается арность до четырёх, имена могут быть новыми
строками в UTF-8, но семантическая генерализация НЕ гарантируется.

`Rule = (action, params, conditions, additions, removals)`;
`Action = (verb, tuple[entity_id,...])`.

Инвариантность к идентификаторам: ID не кодируются в эмбеддинги; они используются
только для сравнения ссылок на один и тот же объект. Признаки нейросети — типы,
имена предикатов, роли аргументов, указанные предусловия и эффекты, и факты.
Transformer не использует позиционные эмбеддинги на множестве фактов.

## 4. Целевая функция

`L = BCE(validity) + WeightedCE(KEEP|ADD|REMOVE) + 0.2*(1-cos(z_pred,z_target_EMA))`

При обучении эталонный `oracle.step` строит истинные пары вход/выход.
Кандидаты содержат все текущие факты и синтаксически подставленные следствия
описанного правила, но **никакие предусловия при генерации кандидатов не
проверяются**; код не применяет символические изменения при инференсе.
Нейросеть должна сама решить, допустимо ли действие и какие изменения нужны.

**Риски:** классификатор может выучить бездействие; декодер с внешней
генерацией кандидатов не умеет порождать новые типы эффектов вне схемы;
усреднение UTF-8 байтов не понимает естественный язык. CE не решает автоматически
проблему долгого роллаута. Эффективность и качество зависят от оптимизации.

## 5. Проверки против манифеста

| Пункт манифеста | Реализация / тест | Текущий статус |
| --- | --- | --- |
| Разные экземпляры объекта | `World.entities`, `facts` | Структурно да |
| Отношения и n-арность | `Atom` до 4 | Частично |
| Новые имена типов/предикатов | UTF-8 bytes | Принимает, не гарантирует понимание |
| Правила конкретного мира | `Rule` как input | Частично; узкая грамматика |
| Правило `fits` vs `powers` | `counterfactual()` | Проверяется, не гарантировано |
| Неприкосновенность прочих фактов | neural KEEP + измерение frame_errors | Проверяется |
| Отвергнутое действие => нет изменений | neural validity gate | Проверяется |
| Перенумерация объектов | `test_relabel_equivariance()` | Автотест |
| Многошаговая автономность | `rollout()` 1/2/4/8 | Проверяется |
| Чуждые миры/ресурсы/таймеры | Нет полноценной реализации | Следующая стадия |
| Текстовый интерфейс | Нет | Стадия C |

## 6. Сравнение и план модернизации

**Этап 0 (данный архив).** Воспроизвести принцип JEPA с EMA на структурных
данных без заимствования весов. Не путать с дообучением оригинала.

**Этап 1.** Собрать benchmark с чистым случайным split, out-of-distribution
правилами, counterfactual pairs и многошаговой точностью. Сравнить baseline
`no-op`, rule-agnostic model, моделирование без JEPA, oracle.

**Этап 2.** Добавить числовые свойства, n-арность произвольной длины,
условия `not`, составные эффекты, таймеры и причинные процессы. Перейти к
графовому message passing и learned effect candidate generation.

**Этап 3.** Крупные миры, новые домены, ансамбли неопределённости, анализ
латентного коллапса. Только после доказанной структуры рассматривать LLM
для парсинга языка и reuse оригинальных encoder weights как отдельные
эксперименты.

## 7. Проверяемые условия успеха (целевые, не измеренные)

1. OOD-validity и OOD-exact-state не должны деградировать до простого no-op.
2. Counterfactual: смена `fits` ↔ `powers` для того же мира меняет прогноз.
3. Renaming: все логиты инвариантны к согласованной перестановке идентификаторов.
4. Autonomous 8-step rollout: измеряем финальную точность и сравниваем baseline.
5. Frame: ложные изменения должны быть редки и уменьшаются с обучением.

Эти условия НЕ являются уже подтверждёнными метриками. Отчёт `results/eval.json`
содержит фактические значения после пользовательского обучения.
