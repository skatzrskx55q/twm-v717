from .data import canonical_demo
from .oracle import step as oracle_step
from .schema import world_string
from .train import load


def demo(model):
    world, actions = canonical_demo()
    truth, pred = world.copy(), world.copy()
    print('ИСХОДНЫЙ МИР\n', world_string(world))
    for k, action in enumerate(actions, 1):
        truth, actual_valid = oracle_step(truth, action)  # EVALUATION ONLY
        pred, predicted_valid, conf = model.predict(pred, action)
        print(f'\nШаг {k}: {action.name}{action.args}  '
              f'нейросеть: {predicted_valid} p={conf:.3f}; эталон: {actual_valid}')
        print('Совпало:', pred.facts == truth.facts)
        print('Предсказанные факты:\n', world_string(pred))
    return pred, truth


if __name__ == '__main__':
    demo(load())
