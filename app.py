# Streamlit-приложение к ДЗ 1: EDA, предсказание цены машины и веса модели
# запуск: streamlit run app.py
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score

from preprocessing import (TARGET, business_metric, clean_dataset, model_categories, model_reference,
                           prepare_features)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'model.pickle'
TRAIN_PATH = BASE_DIR / 'data' / 'cars_train.csv'
TEST_PATH = BASE_DIR / 'data' / 'cars_test.csv'

NUMERIC_EDA = ['max_power', 'year', 'km_driven', 'engine', 'mileage']
CATEGORICAL_EDA = ['transmission', 'fuel', 'seller_type', 'owner', 'seats']
POS_COLOR, NEG_COLOR = '#2a6fdb', '#d64545'
CATEGORY_COLORS = ['#2a6fdb', '#e8730c', '#2ca02c', '#9467bd', '#d64545']  # цвета для категорий, чтобы точки хорошо различались

st.set_page_config(page_title='Цена подержанного авто', page_icon='🚗', layout='wide')


def fmt_price(value: float) -> str:
    return f'{value:,.0f}'.replace(',', ' ') + ' ₹'


@st.cache_resource
def load_artifact() -> dict:
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_eda_data(medians: dict):
    train = clean_dataset(pd.read_csv(TRAIN_PATH), medians, deduplicate=True)
    test = clean_dataset(pd.read_csv(TEST_PATH), medians)
    return train, test


@st.cache_data
def load_example_csv() -> pd.DataFrame:
    return pd.read_csv(TEST_PATH).head(50)


@st.cache_data
def coefficient_table(_artifact: dict, train: pd.DataFrame) -> pd.DataFrame:
    # таблица весов Ridge: что за признак, относительно какой категории, сколько таких машин в train
    prep = _artifact['pipeline'].named_steps['prep']
    model = _artifact['pipeline'].named_steps['model']
    scaler = prep.named_transformers_['num']
    encoder = prep.named_transformers_['cat']

    rows = []
    for feature, std in zip(_artifact['num_features'], scaler.scale_):
        rows.append({'название': feature, 'признак': feature, 'тип': 'числовой', 'std в train': std,
                     'смысл': f'рост {feature} на 1 std (примерно {std:,.1f})', 'объектов в train': len(train)})
    for feature, cats, drop_idx in zip(_artifact['cat_features'], encoder.categories_, encoder.drop_idx_):
        for i, value in enumerate(cats):
            if i == drop_idx:
                continue
            rows.append({'название': f'{feature} = {value}', 'признак': feature, 'тип': 'категория', 'std в train': np.nan,
                         'смысл': f'{feature} = {value} вместо {cats[drop_idx]}',
                         'объектов в train': int((train[feature] == value).sum())})
    table = pd.DataFrame(rows)
    table['коэффициент'] = model.coef_
    table['эффект на 1 единицу'] = table['коэффициент'] / table['std в train']
    table['влияние'] = np.where(table['коэффициент'] >= 0, 'увеличивает цену', 'уменьшает цену')
    return table


artifact = load_artifact()
pipeline = artifact['pipeline']
categories = model_categories(artifact)
reference = model_reference(artifact)
train_df, test_df = load_eda_data(artifact['train_medians'])

# ------------------------------------------------------------------ сайдбар
with st.sidebar:
    st.header('Модель')
    st.markdown(
        '**Ridge-регрессия.** Числовые признаки стандартизованы, категориальные закодированы One-Hot. '
        f'Обучена на {len(train_df):,} объектах train после удаления дублей.'.replace(',', ' ')
    )
    metrics = artifact['metrics']
    c1, c2 = st.columns(2)
    c1.metric('R2 train', f"{metrics['R2 train']:.3f}")
    c2.metric('R2 test', f"{metrics['R2 test']:.3f}")
    st.metric('RMSE test', fmt_price(np.sqrt(metrics['MSE test'])))
    st.metric('Прогнозов с ошибкой до 10% (test)', f"{artifact['business_metric_test']:.1%}",
              help='Бизнес-метрика из части 4: доля прогнозов, которые отличаются от реальной цены не больше чем на 10%.')
    st.caption('Данные: объявления о продаже подержанных машин в Индии, цены в рупиях (₹).')

st.title('🚗 Сколько стоит подержанный автомобиль?')
st.caption('Домашнее задание №1 по машинному обучению: линейная регрессия для предсказания цены автомобиля.')

tab_eda, tab_predict, tab_weights = st.tabs(['📊 Данные (EDA)', '🔮 Предсказание', '⚖️ Веса модели'])

# ------------------------------------------------------------------ EDA
with tab_eda:
    sample_name = st.radio('Выборка', ['train', 'test'], horizontal=True,
                           help='train после удаления дублей, как в ноутбуке, test без изменений.')
    df = train_df if sample_name == 'train' else test_df

    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Объектов', f'{len(df):,}'.replace(',', ' '))
    k2.metric('Медианная цена', fmt_price(df[TARGET].median()))
    k3.metric('Средняя цена', fmt_price(df[TARGET].mean()))
    k4.metric('Медианный год', int(df['year'].median()))

    left, right = st.columns(2)
    with left:
        log_hist = st.toggle('Логарифм цены', value=False, key='log_hist')
        values = np.log1p(df[TARGET]) if log_hist else df[TARGET]
        fig = px.histogram(x=values, nbins=60, title='Распределение цены',
                           labels={'x': 'log(1 + цена)' if log_hist else 'цена, ₹'})
        fig.update_layout(yaxis_title='объектов', bargap=0.03)
        st.plotly_chart(fig)
        st.caption(f'Асимметрия: {values.skew():.2f}. Цена сильно скошена вправо, а после логарифма распределение почти симметрично.')
    with right:
        corr = df.select_dtypes('number').corr()
        fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                        title='Корреляции Пирсона', aspect='auto')
        st.plotly_chart(fig)

    st.subheader('Цена и признаки')
    c1, c2, c3 = st.columns(3)
    x_feature = c1.selectbox('Признак по оси X', NUMERIC_EDA)
    color_feature = c2.selectbox('Цвет точек', ['transmission', 'fuel', 'seller_type', 'owner', 'нет'])
    log_scatter = c3.toggle('Лог-шкала цены', value=True, key='log_scatter')
    fig = px.scatter(df, x=x_feature, y=TARGET, color=None if color_feature == 'нет' else color_feature,
                     log_y=log_scatter, opacity=0.5, render_mode='svg', hover_data=['name', 'year', 'km_driven'],
                     color_discrete_sequence=CATEGORY_COLORS,
                     title=f'Цена vs {x_feature}', labels={TARGET: 'цена, ₹'})
    st.plotly_chart(fig)

    c1, c2 = st.columns([1, 3])
    box_feature = c1.selectbox('Категориальный признак', CATEGORICAL_EDA)
    log_box = c1.toggle('Лог-шкала цены', value=True, key='log_box')
    plot_df = df.assign(**{box_feature: df[box_feature].astype(str)})
    order = plot_df.groupby(box_feature)[TARGET].median().sort_values().index.tolist()
    fig = px.box(plot_df, x=box_feature, y=TARGET, category_orders={box_feature: order}, log_y=log_box,
                 points=False, title=f'Цена по {box_feature} (по возрастанию медианы)', labels={TARGET: 'цена, ₹'})
    c2.plotly_chart(fig)
    counts = plot_df[box_feature].value_counts().reindex(order)
    c1.dataframe(counts.rename('объектов'))

    with st.expander('Посмотреть данные'):
        st.dataframe(df.head(300), hide_index=True)


# ------------------------------------------------------------------ Предсказание
def render_contributions(X: pd.DataFrame):
    # waterfall: как из базовой цены (intercept) получается прогноз для одной машины
    prep = pipeline.named_steps['prep']
    model = pipeline.named_steps['model']
    table = coefficient_table(artifact, train_df)
    transformed = prep.transform(X)
    if hasattr(transformed, 'toarray'):  # ColumnTransformer может вернуть разреженную матрицу
        transformed = transformed.toarray()
    contributions = np.asarray(transformed)[0] * model.coef_
    parts = pd.DataFrame({'название': table['название'], 'вклад': contributions})
    parts = parts[parts['вклад'].abs() > 1].sort_values('вклад', key=np.abs, ascending=False)
    fig = go.Figure(go.Waterfall(
        orientation='v',
        x=['базовая цена'] + parts['название'].tolist() + ['прогноз'],
        y=[model.intercept_] + parts['вклад'].tolist() + [0],
        measure=['absolute'] + ['relative'] * len(parts) + ['total'],
        increasing={'marker': {'color': POS_COLOR}}, decreasing={'marker': {'color': NEG_COLOR}},
        totals={'marker': {'color': '#6b7280'}},
    ))
    fig.update_layout(title='Из чего складывается прогноз', yaxis_title='₹', showlegend=False)
    st.plotly_chart(fig)
    st.caption(
        'Базовая цена (intercept) это прогноз для машины со средними числовыми признаками и самыми частыми категориями: '
        + ', '.join(f'{k} = {v}' for k, v in reference.items())
        + '. Числовые признаки дают вклад относительно среднего по train.'
    )


def render_manual_input():
    def index_of(feature):
        return categories[feature].index(reference[feature])

    with st.form('manual_input'):
        c1, c2, c3 = st.columns(3)
        year = c1.number_input('Год выпуска', min_value=1980, max_value=2025, value=2015, step=1)
        km_driven = c1.number_input('Пробег, км', min_value=0, max_value=3_000_000, value=60_000, step=5_000)
        fuel = c1.selectbox('Топливо', categories['fuel'], index=index_of('fuel'))
        transmission = c2.selectbox('Коробка передач', categories['transmission'], index=index_of('transmission'))
        seller_type = c2.selectbox('Продавец', categories['seller_type'], index=index_of('seller_type'))
        owner = c2.selectbox('Владелец', categories['owner'], index=index_of('owner'))
        engine = c3.number_input('Объем двигателя, куб. см', min_value=500, max_value=7000, value=1248, step=50)
        max_power = c3.number_input('Мощность, bhp', min_value=20.0, max_value=700.0, value=82.0, step=1.0)
        mileage = c3.number_input('Экономичность: км на 1 л (1 кг газа)', min_value=5.0, max_value=50.0, value=19.4,
                                  step=0.1, help='Столбец mileage: kmpl для бензина/дизеля, km/kg для CNG/LPG.')
        seats = st.select_slider('Количество мест', options=[int(s) for s in categories['seats']],
                                 value=int(reference['seats']))
        submitted = st.form_submit_button('Рассчитать цену', type='primary')

    if not submitted:
        st.info('Заполните признаки и нажмите "Рассчитать цену".')
        return

    row = pd.DataFrame([{'year': year, 'km_driven': km_driven, 'fuel': fuel, 'seller_type': seller_type,
                         'transmission': transmission, 'owner': owner, 'mileage': mileage, 'engine': engine,
                         'max_power': max_power, 'seats': seats}])
    X, _ = prepare_features(row, artifact)
    prediction = float(pipeline.predict(X)[0])

    if prediction <= 0:
        st.error(f'Модель выдала цену меньше нуля ({fmt_price(prediction)}). У линейной модели так бывает '
                 'на старых дешевых машинах, для них линейная зависимость плохо работает.')
    else:
        st.metric('Прогноз цены', fmt_price(prediction))
        st.caption(f"Средняя ошибка модели на test (RMSE) примерно {fmt_price(np.sqrt(artifact['metrics']['MSE test']))}, "
                   f"ошибка до 10% примерно у {artifact['business_metric_test']:.0%} прогнозов. Так что цена примерная.")
    render_contributions(X)


def render_csv_input():
    st.markdown(
        'Загрузите CSV со столбцами `' + '`, `'.join(artifact['feature_order']) + '`. '
        'Можно прямо в формате исходного датасета: из значений типа `23.4 kmpl`, `1248 CC`, `74 bhp` единицы уберутся сами, '
        'а лишние столбцы (`name`, `torque` и т.д.) не используются. Если в файле есть `selling_price`, посчитаются метрики качества.'
    )
    example = load_example_csv()
    c1, c2 = st.columns([1, 1])
    c1.download_button('⬇️ Скачать пример CSV (50 машин из test)', example.to_csv(index=False).encode('utf-8'),
                       file_name='example_cars.csv', mime='text/csv')
    use_example = c2.toggle('Использовать пример без загрузки', value=False)
    uploaded = st.file_uploader('CSV-файл', type=['csv'])

    if uploaded is None and not use_example:
        return
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
        except Exception as error:  # битый файл, не тот разделитель и т.п.
            st.error(f'Не удалось прочитать CSV: {error}')
            return
    else:
        data = example.copy()

    try:
        X, notes = prepare_features(data, artifact)
    except ValueError as error:
        st.error(str(error))
        return
    if notes:
        st.warning('Что пришлось поправить во входных данных:\n' + '\n'.join(f'- {note}' for note in notes))

    predictions = pipeline.predict(X)
    result = data.copy()
    result.insert(0, 'predicted_price', predictions.round())
    n_negative = int((predictions <= 0).sum())
    if n_negative:
        st.warning(f'Для {n_negative} из {len(result)} машин модель предсказала цену меньше нуля. '
                   'Это проблема линейной модели на обычной (не логарифмированной) цене.')

    if TARGET in data.columns:
        y = pd.to_numeric(data[TARGET], errors='coerce')
        mask = (y > 0).to_numpy()
        if mask.sum() >= 2:
            y_true, y_pred = y[mask].to_numpy(), predictions[mask]
            m1, m2, m3 = st.columns(3)
            m1.metric('R2', f'{r2_score(y_true, y_pred):.3f}')
            m2.metric('RMSE', fmt_price(np.sqrt(mean_squared_error(y_true, y_pred))))
            m3.metric('Ошибка до 10%', f'{business_metric(y_true, y_pred):.1%}')
            fig = px.scatter(x=y_true, y=y_pred, opacity=0.6, labels={'x': 'реальная цена, ₹', 'y': 'прогноз, ₹'},
                             title='Прогноз vs реальная цена')
            lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
            fig.add_trace(go.Scatter(x=lim, y=lim, mode='lines', line={'dash': 'dash', 'color': 'gray'}, name='идеал'))
            st.plotly_chart(fig)

    st.dataframe(result, hide_index=True)
    st.download_button('⬇️ Скачать предсказания', result.to_csv(index=False).encode('utf-8'),
                       file_name='predictions.csv', mime='text/csv', type='primary')


with tab_predict:
    mode = st.radio('Как задать автомобиль', ['Ввести признаки вручную', 'Загрузить CSV'], horizontal=True)
    if mode == 'Ввести признаки вручную':
        render_manual_input()
    else:
        render_csv_input()

# ------------------------------------------------------------------ Веса модели
with tab_weights:
    coefs = coefficient_table(artifact, train_df)
    st.markdown(
        '**Как читать веса.** Для числовых признаков вес показывает, на сколько изменится прогноз цены, если признак '
        'вырастет на одно стандартное отклонение, а остальное не поменяется. Для категорий вес показывает, насколько '
        'машина с этой категорией дороже или дешевле, чем с базовой (самой частой): '
        + ', '.join(f'`{k} = {v}`' for k, v in reference.items()) + '.'
    )
    c1, c2 = st.columns(2)
    kinds = c1.multiselect('Типы признаков', ['числовой', 'категория'], default=['числовой', 'категория'])
    min_count = c2.slider('Скрыть категории, у которых в train меньше N объектов', 0, 200, 0, step=5,
                          help='Веса редких категорий посчитаны всего по нескольким машинам, им лучше не верить.')
    view = coefs[coefs['тип'].isin(kinds) & (coefs['объектов в train'] >= min_count)]
    view = view.sort_values('коэффициент', key=np.abs)

    if view.empty:
        st.info('Под выбранные фильтры не попал ни один признак.')
    else:
        fig = px.bar(view, x='коэффициент', y='название', orientation='h', color='влияние',
                     color_discrete_map={'увеличивает цену': POS_COLOR, 'уменьшает цену': NEG_COLOR},
                     hover_data={'смысл': True, 'объектов в train': True, 'влияние': False, 'название': False},
                     title='Коэффициенты Ridge-регрессии')
        fig.update_layout(height=max(320, 26 * len(view) + 120), yaxis_title='', xaxis_title='₹',
                          yaxis={'categoryorder': 'array', 'categoryarray': view['название'].tolist()})
        st.plotly_chart(fig)

    rare = coefs[(coefs['тип'] == 'категория') & (coefs['объектов в train'] < 30)]
    if len(rare):
        st.warning('Редкие категории (меньше 30 объектов в train): '
                   + ', '.join(f"{r['название']} ({r['объектов в train']})" for _, r in rare.iterrows())
                   + '. Их весам лучше не верить. Например, `owner = Test Drive Car` это всего 4 машины, и три из них Audi A6 примерно за 6 млн.')

    st.metric('Свободный член (intercept)', fmt_price(pipeline.named_steps['model'].intercept_),
              help='Прогноз для машины со средними числовыми признаками и базовыми категориями.')

    numeric = coefs[coefs['тип'] == 'числовой'][['название', 'коэффициент', 'std в train', 'эффект на 1 единицу']]
    st.markdown('**Числовые признаки в исходных единицах**')
    st.dataframe(
        numeric, hide_index=True,
        column_config={
            'коэффициент': st.column_config.NumberColumn('на 1 std, ₹', format='%.0f'),
            'std в train': st.column_config.NumberColumn('1 std =', format='%.2f'),
            'эффект на 1 единицу': st.column_config.NumberColumn('на 1 единицу признака, ₹', format='%.2f'),
        },
    )
    with st.expander('Все коэффициенты таблицей'):
        st.dataframe(coefs[['название', 'тип', 'коэффициент', 'смысл', 'объектов в train']], hide_index=True,
                     column_config={'коэффициент': st.column_config.NumberColumn(format='%.0f')})
