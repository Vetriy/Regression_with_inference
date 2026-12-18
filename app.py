import secrets
from pathlib import Path
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


with Path(__file__).with_name('model.pickle').open('rb') as file:
    params = pickle.load(file)

def predict_price(data):
    df = data.drop(columns='selling_price', errors='ignore').copy()
    df['name'] = df['name'].str.split().str[0]
    for i in ['mileage', 'engine', 'max_power']:
        df[i] = df[i].astype('string').str.extract(r'^([0-9]+\.?[0-9]*)', expand=False).astype(float)
    df['torque'] = df['torque'].astype('string').str.lower().str.replace(',', '', regex=False)
    df['max_torque_rpm'] = df['torque'].str.extract(r'(?:@|at|/)\s*(?:[0-9]+\s*[-~]\s*)?([0-9]+)', expand=False).astype(float)
    kgm_mask = df['torque'].str.contains('kgm', na=False) & ~df['torque'].str.contains('nm', na=False)
    df['torque'] = df['torque'].str.extract(r'^([0-9]+\.?[0-9]*)', expand=False).astype(float)
    df.loc[kgm_mask, 'torque'] *= 9.80665
    df = df.fillna(params['medians'])
    df[['seats', 'engine']] = df[['seats', 'engine']].astype(int)

    encoded = pd.DataFrame(params['ohe'].transform(df[params['cat_cols']]),
                           columns=params['ohe'].get_feature_names_out(), index=df.index)
    df = pd.concat([encoded, df.drop(columns=params['cat_cols'])], axis=1)

    q1, q2, q3 = params['quartiles']
    df['engine_sq'] = df['engine'] ** 2
    df['power_sq'] = df['max_power'] ** 2
    df['engine_power'] = df['engine'] * df['max_power']
    df['age_power'] = (2020 - df['year']) * df['max_power']
    df['mileage_q2'] = df['mileage'].between(q1, q2, inclusive='right').astype(int)
    df['mileage_q3'] = df['mileage'].between(q2, q3, inclusive='right').astype(int)
    df['mileage_q4'] = (df['mileage'] > q3).astype(int)

    cols = params['cols_fe']
    df[cols] = params['normalizer'].transform(df[cols])
    return params['model'].predict(df[params['columns']])



@st.cache_resource(ttl=3600, max_entries=30)
def saved_table(key, _table=None):
    return _table

st.title('Предсказание стоимости автомобилей')
file = st.file_uploader('Загрузите CSV с характеристиками автомобилей', type='csv')
if file is not None and file.file_id != st.session_state.get('last_file'):
    try:
        cars = pd.read_csv(file)
        cars['Прогноз цены'] = predict_price(cars).round(2)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        st.error('Проверьте названия столбцов и формат CSV. Нужны данные в исходном формате.')
        st.stop()
    key = secrets.token_urlsafe(32)
    saved_table(key, cars)
    st.query_params['table'] = key
    st.session_state.last_file = file.file_id
key = st.query_params.get('table')
cars = saved_table(key) if key else None
eda, prediction, weights = st.tabs(['Анализ данных', 'Прогноз', 'Коэффициенты'])


if cars is None:
    with eda:
        st.info('Загрузите CSV для построения графиков.')
    with prediction:
        st.info('Загрузите CSV для получения прогноза.')
else:
    with eda:
        power = cars['max_power'].astype('string').str.extract(r'([0-9]+[.]?[0-9]*)', expand=False).astype(float)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(power.dropna(), bins=12, color='steelblue', edgecolor='white')
        ax.grid(axis='y', alpha=0.25)
        ax.set(title='Распределение мощности', xlabel='Мощность, bhp', ylabel='Количество автомобилей')
        st.pyplot(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(cars['year'], cars['km_driven'], alpha=0.6)
        ax.grid(alpha=0.25)
        ax.set(title='Пробег и год выпуска', xlabel='Год выпуска', ylabel='Пробег, км')
        st.pyplot(fig)
        plt.close(fig)

        engine = cars['engine'].astype('string').str.extract(r'([0-9]+[.]?[0-9]*)', expand=False).astype(float)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(engine, power, alpha=0.6)
        ax.set(title='Мощность и объем двигателя', xlabel='Объем двигателя, см³', ylabel='Мощность, bhp')
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

        fuel = cars['fuel'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(fuel.index, fuel.values)
        ax.set(title='Количество автомобилей по типу топлива', xlabel='Тип топлива', ylabel='Количество автомобилей')
        ax.grid(axis='y', alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(power, cars['Прогноз цены'] / 1000, alpha=0.65)
        ax.set(title='Прогноз стоимости и мощность автомобиля', xlabel='Мощность, bhp', ylabel='Прогноз цены, тыс. ')
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)
    with prediction:
        st.dataframe(cars)

with weights:
    coef = pd.Series(params['model'].coef_, index=params['columns'])
    fig, ax = plt.subplots(figsize=(9, 14))
    coef.sort_values().plot.barh(ax=ax)
    ax.set_title('Коэффициенты Ridge')
    ax.grid(axis='x', alpha=0.25)
    ax.axvline(0, color='black', linewidth=0.8)
    st.pyplot(fig)
    plt.close(fig)