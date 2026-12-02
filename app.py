from pathlib import Path
import matplotlib.pyplot as plt
import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).parent / "car_price_model.pickle"
# __file__ — путь к этому файлу; parent — его папка;
# / — соединить путь с именем файла
DATA_URL = (
    "https://raw.githubusercontent.com/"
    "Murcha1990/MLDS_ML_2022/main/"
    "Hometasks/HT1/cars_train.csv"
)

@st.cache_resource
# Прочитать модель один раз на весь сервер
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Нет файла car_price_model.pickle. "
        "Сначала выполните ноутбук."
    )
    st.stop()


model = load_model()
features = list(model.feature_names_in_)
# Колонки, на которых модель обучалась

@st.cache_data
# Скачать данные один раз и сохранить их в кэше
def load_data():
    return pd.read_csv(DATA_URL)
st.title("Предсказание стоимости автомобиля")
st.caption("Модель Ridge на данных о подержанных автомобилях.")


with st.form("car"):
    left, right = st.columns(2)

    with left:
        year = st.number_input(
            "Год выпуска",
            min_value=1983,
            max_value=2026,
            value=2015,
        )

        km_driven = st.number_input(
            "Пробег, км",
            min_value=0,
            max_value=3_000_000,
            value=50_000,
            step=1_000,
        )

        mileage = st.number_input(
            "Расход топлива",
            min_value=0.0,
            max_value=50.0,
            value=19.37,
            step=0.1,
        )

        engine = st.number_input(
            "Объём двигателя, CC",
            min_value=500,
            max_value=5_000,
            value=1_248,
            step=10,
        )

        max_power = st.number_input(
            "Мощность, bhp",
            min_value=0.0,
            max_value=500.0,
            value=81.86,
            step=1.0,
        )

    with right:
        fuel = st.selectbox(
            "Тип топлива",
            ["Diesel", "Petrol", "CNG", "LPG"],
        )

        seller_type = st.selectbox(
            "Тип продавца",
            [
                "Individual",
                "Dealer",
                "Trustmark Dealer",
            ],
        )

        transmission = st.selectbox(
            "Коробка передач",
            ["Manual", "Automatic"],
        )

        owner = st.selectbox(
            "Владелец",
            [
                "First Owner",
                "Second Owner",
                "Third Owner",
                "Fourth & Above Owner",
                "Test Drive Car",
            ],
        )

        seats = st.selectbox(
            "Количество мест",
            [2, 4, 5, 6, 7, 8, 9, 10, 14],
            index=2,
        )

    submitted = st.form_submit_button(
        "Предсказать стоимость"
    )


if submitted:
    car = pd.DataFrame(
        [
            {
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
            }
        ]
    )

    prediction = float(model.predict(car[features])[0])

    if prediction < 0:
        st.warning(
            "Модель получила отрицательное значение, "
            "поэтому стоимость ограничена нулём."
        )
        prediction = 0.0

    st.metric(
        "Предсказанная стоимость",
        f"{prediction:,.0f}",
    )
st.subheader("Анализ данных")

try:
    data = load_data()

    left_chart, right_chart = st.columns(2)

    with left_chart:
        st.write("Распределение стоимости автомобилей")

        fig, ax = plt.subplots()

        ax.hist(
            data["selling_price"],
            bins=40,
            edgecolor="black",
        )

        ax.set_xlabel("Стоимость")
        ax.set_ylabel("Количество автомобилей")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right_chart:
        st.write("Зависимость стоимости от мощности")

        plot_data = data[
            ["max_power", "selling_price"]
        ].copy()

        plot_data["max_power"] = (
            plot_data["max_power"]
            .astype("string")
            .str.replace(" bhp", "", regex=False)
        )

        plot_data["max_power"] = pd.to_numeric(
            plot_data["max_power"],
            errors="coerce",
        )

        plot_data = plot_data.dropna()

        fig, ax = plt.subplots()

        ax.scatter(
            plot_data["max_power"],
            plot_data["selling_price"],
            alpha=0.4,
        )

        ax.set_xlabel("Мощность, bhp")
        ax.set_ylabel("Стоимость")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.write(
        "Большая часть автомобилей находится в нижнем "
        "ценовом диапазоне. Также видно, что с ростом "
        "мощности стоимость автомобиля чаще увеличивается."
    )

except Exception as error:
    st.warning(
        f"Не удалось загрузить данные для графиков: {error}"
    )
st.subheader("Коэффициенты модели")

preprocessor = model.named_steps["preprocessor"]
ridge = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()

coefficients = pd.DataFrame(
    {
        "Признак": feature_names,
        "Коэффициент": ridge.coef_,
    }
)

coefficients["Признак"] = (
    coefficients["Признак"]
    .str.replace("categorical__", "", regex=False)
    .str.replace("remainder__", "", regex=False)
)

coefficients = coefficients.sort_values(
    "Коэффициент"
)

colors = [
    "steelblue" if value >= 0 else "tomato"
    for value in coefficients["Коэффициент"]
]

fig, ax = plt.subplots(figsize=(10, 8))

ax.barh(
    coefficients["Признак"],
    coefficients["Коэффициент"],
    color=colors,
)

ax.axvline(
    0,
    color="black",
    linewidth=1,
)

ax.set_xlabel("Значение коэффициента")
ax.set_ylabel("Признак")
ax.set_title("Коэффициенты модели Ridge")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.write(
    "Положительный коэффициент увеличивает прогноз стоимости, "
    "а отрицательный уменьшает его."
)

st.dataframe(
    coefficients.sort_values(
        "Коэффициент",
        key=abs,
        ascending=False,
    ),
    hide_index=True,
)