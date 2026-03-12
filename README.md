# ДЗ-6: Gradient Boosting

## План работы
1. Реализовать градиентные бустинги для задач регрессии и **бинарной** классификации.
2. Для задачи регрессии лосс это квадратичная ошибка, для бинарной классификации -- logloss.
3. Для дополнительных пояснений за что каждый параметр и метод отвечает следует обращаться к документации sklearn классов [GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html) и [GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html).
4. В качестве реализации дерева решения использован класс [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html).
5. Ознакомиться с тестами, как и что проверяется вы сможете в папке tests.
6. Решение должно быть по качеству менее чем на 10% хуже sklean.

Используемые технологии:
- Sklearn
- Numpy
- Pytest