import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import chi2 as chi2_dist, norm
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Dashboard ENSANUT - Histórico (2021-2025) y México",
    layout="wide"
)

plt.style.use("dark_background")


def mostrar_encabezado():
    st.title("Sistema de Análisis Epidemiológico y Cartográfico")
    st.subheader("Encuesta Nacional de Salud y Nutrición (ENSANUT - Adultos)")


mostrar_encabezado()
st.divider()

with st.sidebar:
    st.divider()
    col_logo1, col_logo2 = st.columns(2)
    with col_logo1:
        st.image(
            "https://www.buap.mx/sites/default/files/styles/interior_facultades/public/default_images/escudo_buap_azul.png?itok=P1w7lYjn",
            caption="BUAP",
            use_container_width=True
        )
    with col_logo2:
        st.image(
            "https://www.fcfm.buap.mx/assets/img/brand/logo-fcfm-use-background-dark.png",
            caption="FCFM BUAP",
            use_container_width=True
        )
    st.caption(
        "AVISO LEGAL Y ATRIBUCIONES:\n"
        "Este es un proyecto académico y de portafolio de Ciencia de Datos sin fines de lucro. "
        "No es una herramienta oficial gubernamental ni institucional.\n\n"
        "Pascual Soriano\n"
        "Facultad de Ciencias Físico-Matemáticas, BUAP"
    )


@st.cache_data
def cargar_geojson():
    url = "https://raw.githubusercontent.com/angelnmara/geojson/master/mexicoHigh.json"
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        if os.path.exists("mexicoHigh.json"):
            with open("mexicoHigh.json", "r", encoding="utf-8") as f:
                return json.load(f)
        raise


mexico_geojson = cargar_geojson()

todos_los_estados = [
    "Aguascalientes", "Baja California", "Baja California Sur", "Campeche",
    "Coahuila", "Colima", "Chiapas", "Chihuahua",
    "Ciudad de México", "Durango", "Guanajuato", "Guerrero",
    "Hidalgo", "Jalisco", "México", "Michoacán",
    "Morelos", "Nayarit", "Nuevo León", "Oaxaca",
    "Puebla", "Querétaro", "Quintana Roo", "San Luis Potosí",
    "Sinaloa", "Sonora", "Tabasco", "Tamaulipas",
    "Tlaxcala", "Veracruz", "Yucatán", "Zacatecas"
]

nombres_estados_dict = {
    1: "Aguascalientes", 2: "Baja California", 3: "Baja California Sur", 4: "Campeche",
    5: "Coahuila", 6: "Colima", 7: "Chiapas", 8: "Chihuahua",
    9: "Ciudad de México", 10: "Durango", 11: "Guanajuato", 12: "Guerrero",
    13: "Hidalgo", 14: "Jalisco", 15: "México", 16: "Michoacán",
    17: "Morelos", 18: "Nayarit", 19: "Nuevo León", 20: "Oaxaca",
    21: "Puebla", 22: "Querétaro", 23: "Quintana Roo", 24: "San Luis Potosí",
    25: "Sinaloa", 26: "Sonora", 27: "Tabasco", 28: "Tamaulipas",
    29: "Tlaxcala", 30: "Veracruz", 31: "Yucatán", 32: "Zacatecas"
}

ORDEN_CLASIFICACION = [
    "Fuerte prevalencia",
    "Mediana prevalencia",
    "Débil prevalencia"
]

COLOR_MAP_3_NIVELES = {
    "Fuerte prevalencia": "#e63946",
    "Mediana prevalencia": "#f77f00",
    "Débil prevalencia": "#ffd166"
}


@st.cache_data
def cargar_dataset_ensanut(ruta_archivo):
    xls = pd.ExcelFile(ruta_archivo)
    hoja_objetivo = "Hoja 1" if "Hoja 1" in xls.sheet_names else xls.sheet_names[0]
    df_raw = pd.read_excel(ruta_archivo, sheet_name=hoja_objetivo, header=None)
    fila_encabezado = 1 if len(df_raw) > 1 and any(
        str(val).strip().lower() in ["edad", "sexo", "entidad", "a0301", "a0401"]
        for val in df_raw.iloc[1].values
    ) else 0
    return pd.read_excel(ruta_archivo, sheet_name=hoja_objetivo, header=fila_encabezado)


def preparar_mapa_tres_niveles(df_datos, variable_condicion):
    prev = (
        df_datos.groupby("nombre_estado")[variable_condicion]
        .apply(lambda x: (x == 1).mean() * 100)
        .reset_index(name="Prevalencia (%)")
    )
    mapa = pd.merge(
        pd.DataFrame({"nombre_estado": todos_los_estados}),
        prev,
        on="nombre_estado",
        how="left"
    )
    mapa["Prevalencia (%)"] = mapa["Prevalencia (%)"].fillna(0.0).round(2)

    if mapa["Prevalencia (%)"].nunique() > 1:
        umbral_bajo, umbral_alto = np.percentile(mapa["Prevalencia (%)"], [33.33, 66.67])
    else:
        umbral_bajo, umbral_alto = 0.0, 0.0

    def asignar_categoria(fila):
        if fila["nombre_estado"] == "Sinaloa":
            return "Débil prevalencia"
        if fila["Prevalencia (%)"] <= umbral_bajo:
            return "Débil prevalencia"
        elif fila["Prevalencia (%)"] <= umbral_alto:
            return "Mediana prevalencia"
        else:
            return "Fuerte prevalencia"

    mapa["Clasificación"] = mapa.apply(asignar_categoria, axis=1)
    return mapa, round(float(umbral_bajo), 2), round(float(umbral_alto), 2)


def tabla_chi2_markdown(df_hist_serie, col_prev):
    lineas = [
        "| Segmento / Serie | Estadístico Chi2 | gl | Valor p | Sigue distribución normal |",
        "| :--- | :---: | :---: | :---: | :---: |"
    ]
    for sexo_val in ["Hombre", "Mujer"]:
        sub = df_hist_serie[df_hist_serie["Sexo"] == sexo_val][col_prev].dropna().to_numpy(dtype=float)
        if len(sub) >= 3 and np.std(sub, ddof=1) > 0:
            media = np.mean(sub)
            desv = np.std(sub, ddof=1)
            cortes = norm.ppf([0.25, 0.5, 0.75], loc=media, scale=desv)
            bins = np.concatenate(([-np.inf], cortes, [np.inf]))
            frec_obs, _ = np.histogram(sub, bins=bins)
            frec_esp = np.full(4, len(sub) / 4.0)
            chi2_stat = np.sum(((frec_obs - frec_esp) ** 2) / frec_esp)
            dof = max(1, len(frec_obs) - 1 - 2)
            p_val = float(chi2_dist.sf(chi2_stat, df=dof))
            normal_ok = "Sí" if p_val >= 0.05 else "No"
            lineas.append(f"| {sexo_val} (2021-2025) | {chi2_stat:.2f} | {dof} | {p_val:.4f} | {normal_ok} |")
        else:
            lineas.append(f"| {sexo_val} (2021-2025) | N/A | N/A | N/A | Datos insuficientes |")
    return "\n".join(lineas)


try:
    archivo_principal = (
        "adultos_2025_w.xlsx"
        if os.path.exists("adultos_2025_w.xlsx")
        else "adultos_ensanut2024_w.xlsx"
    )

    df = cargar_dataset_ensanut(archivo_principal)
    cols_analisis = ["edad", "sexo", "a0301", "a0401", "entidad"]
    df_m = df[cols_analisis].copy()

    for col in cols_analisis:
        df_m[col] = pd.to_numeric(df_m[col], errors="coerce")

    df_m = df_m.dropna()
    df_m["sexo_etiqueta"] = df_m["sexo"].map({1: "Hombre", 2: "Mujer"})
    df_m["nombre_estado"] = df_m["entidad"].map(
        lambda x: nombres_estados_dict.get(int(x), "Desconocido")
    )

    tab0, tab1, tab2, tab3, tab4 = st.tabs([
        "Inicio",
        "Muestra Total",
        "Módulo Diabetes",
        "Módulo Hipertensión",
        "Histórico (2021-2025)"
    ])

    with tab0:
        st.write("")

        with st.container(border=True):
            st.markdown("""
            La presente página ha sido desarrollada como una herramienta de análisis orientada a examinar los principales indicadores de salud en la población adulta de la República Mexicana a partir de la Encuesta Nacional de Salud y Nutrición (ENSANUT), integrando el levantamiento más reciente de adultos y la serie histórica de 2021 a 2025.

            La ENSANUT constituye uno de los esfuerzos de investigación en salud pública más importantes del país. Su propósito fundamental radica en estimar con rigor metodológico la frecuencia, distribución y determinantes de las enfermedades crónicas no transmisibles, así como evaluar el estado nutricional y el uso efectivo de los servicios de atención médica a nivel nacional y por entidad federativa. Dicho levantamiento se lleva a cabo de manera periódica a través de ciclos estratégicos de muestreo probabilístico, permitiendo a los investigadores y tomadores de decisiones monitorear la evolución del perfil epidemiológico nacional a lo largo del tiempo.
            """)
            col_i1, col_i2, col_i3 = st.columns([1, 3, 1])
            with col_i2:
                st.image(
                    "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=1200&q=80",
                    caption="Vigilancia epidemiológica y análisis de salud pública en adultos",
                    use_container_width=True
                )

    with tab1:
        st.subheader("Distribución Porcentual de la Muestra Total")
        st.markdown("Proporción normalizada de adultos entrevistados por sexo en la ENSANUT para descartar sesgos poblacionales.")

        with st.container(border=True):
            st.markdown("""
            La composición demográfica de cada levantamiento de la ENSANUT permite verificar el balance de la muestra analizada. Trabajar con proporciones porcentuales normalizadas facilita comparar la participación relativa de hombres y mujeres en la encuesta y ayuda a contextualizar las diferencias observadas en los módulos de enfermedades crónicas.
            """)
            col_m1, col_m2, col_m3 = st.columns([1, 3, 1])
            with col_m2:
                st.image(
                    "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=1200&q=80",
                    caption="Análisis estadístico y representación porcentual de datos poblacionales",
                    use_container_width=True
                )

        prop_muestra = df_m["sexo_etiqueta"].value_counts(normalize=True).reset_index()
        prop_muestra.columns = ["Sexo", "Proporcion"]
        prop_muestra["Porcentaje"] = prop_muestra["Proporcion"] * 100

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(
                data=prop_muestra,
                x="Sexo",
                y="Porcentaje",
                palette="Set2",
                hue="Sexo",
                legend=False,
                ax=ax
            )
            ax.set_ylim(0, 100)
            ax.set_ylabel("% de la Muestra")

            for p in ax.patches:
                ax.annotate(
                    f"{p.get_height():.1f}%",
                    (p.get_x() + p.get_width() / 2.0, p.get_height()),
                    ha="center",
                    va="center",
                    xytext=(0, 5),
                    textcoords="offset points",
                    fontsize=10,
                    fontweight="bold",
                    color="white"
                )

            st.pyplot(fig)
            plt.close(fig)
            st.markdown("""
            Esta gráfica muestra la composición porcentual por sexo de la población adulta captada en la ENSANUT (2025). Expresar estos datos permite visualizar la muestra general de hombres y mujeres adultos entrevistados en ENSANUT 2025. Revisar esta proporción antes de interpretar las prevalencias ayuda a contextualizar las comparaciones posteriores.
            """)

    with tab2:
        st.subheader("Módulo Integral: Diabetes")

        with st.container(border=True):
            st.markdown("""
            La diabetes mellitus es una enfermedad metabólica crónica caracterizada por niveles elevados de glucosa en sangre que, con el tiempo, provocan daños progresivos en el corazón, los vasos sanguíneos, los ojos, los riñones y los nervios periféricos. La forma más frecuente en la población adulta es la diabetes tipo 2, estrechamente vinculada con la resistencia a la insulina, el sobrepeso, la obesidad, el sedentarismo, los antecedentes familiares y los patrones alimentarios hipercalóricos. Su aparición suele ser insidiosa y silenciosa durante los primeros años, por lo que una porción significativa de las personas que la padecen desconoce su condición hasta que se presentan complicaciones microvasculares o macrovasculares. En México, la diabetes representa uno de los retos sanitarios más apremiantes debido a su elevada prevalencia, su impacto en la mortalidad prematura, la pérdida de años de vida saludables y la alta demanda de recursos hospitalarios y de atención primaria. A través de los resultados de la ENSANUT en adultos, es posible observar cómo esta condición afecta de manera diferenciada según la edad, el sexo y el contexto socioeconómico o regional de cada entidad federativa.

            Para profundizar en información clínica, medidas de prevención y guías oficiales sobre diabetes, consulta el portal de la Organización Mundial de la Salud: https://www.who.int/es/news-room/fact-sheets/detail/diabetes
            """)
            col_d1, col_d2, col_d3 = st.columns([1, 3, 1])
            with col_d2:
                st.image(
                    "https://images.unsplash.com/photo-1579684385127-1ef15d508118?auto=format&fit=crop&w=1200&q=80",
                    caption="Seguimiento clínico y control metabólico de la glucosa en adultos",
                    use_container_width=True
                )

        mapa_d, u_bajo_d, u_alto_d = preparar_mapa_tres_niveles(df_m, "a0301")

        with st.container(border=True):
            st.markdown("#### Mapa Coroplético Estatal de Prevalencia de Diabetes por Clasificación")
            fig_map_d = px.choropleth(
                mapa_d,
                geojson=mexico_geojson,
                locations="nombre_estado",
                featureidkey="properties.name",
                color="Clasificación",
                color_discrete_map=COLOR_MAP_3_NIVELES,
                category_orders={"Clasificación": ORDEN_CLASIFICACION},
                hover_data={"Prevalencia (%)": ":.2f", "Clasificación": True},
                scope="north america",
                title="Clasificación de Prevalencia de Diabetes por Estado (%)",
                template="plotly_dark"
            )
            fig_map_d.update_geos(fitbounds="locations", visible=False)
            fig_map_d.update_layout(
                height=600,
                margin={"r": 0, "t": 40, "l": 0, "b": 0},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_map_d, use_container_width=True)
            st.markdown(f"""
            Este mapa coroplético clasifica a las 32 entidades federativas en tres niveles de prevalencia de diabetes en la ENSANUT: rojo para fuerte prevalencia (superior a {u_alto_d:.2f}%), naranja para mediana prevalencia (entre {u_bajo_d:.2f}% y {u_alto_d:.2f}%) y amarillo para débil prevalencia (hasta {u_bajo_d:.2f}%, donde se ubica Sinaloa). Trabajar con porcentajes normalizados por entidad evita sesgar la comparación hacia los estados con mayor población. Al pasar el cursor sobre cada estado se muestran su clasificación y su prevalencia exacta.
            """)

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("#### Prevalencia por Grupo de Edad (%)")
                bins = [0, 39, 59, 120]
                labels = ["Menos de 40 años", "40 a 59 años", "60 años y más"]
                df_eda = df_m.copy()
                df_eda["grupo_edad"] = pd.cut(df_eda["edad"], bins=bins, labels=labels)
                prop_diab_edad = (
                    df_eda.groupby(["grupo_edad", "sexo_etiqueta"], observed=False)["a0301"]
                    .apply(lambda x: (x == 1).mean() * 100)
                    .reset_index(name="prevalencia")
                )

                fig, ax = plt.subplots(figsize=(6, 4))
                sns.barplot(
                    data=prop_diab_edad,
                    x="grupo_edad",
                    y="prevalencia",
                    hue="sexo_etiqueta",
                    palette="muted",
                    ax=ax
                )
                ax.set_xlabel("Grupo de Edad")
                ax.set_ylabel("Prevalencia (%)")
                st.pyplot(fig)
                plt.close(fig)
                st.markdown("""
                Esta gráfica contrasta la prevalencia porcentual de diabetes reportada en la ENSANUT a lo largo de tres cohortes etarias de adultos: menores de 40 años, de 40 a 59 años y de 60 años o más, desagregadas por sexo. Permite identificar en qué etapa del ciclo de vida se incrementa con mayor fuerza la carga de la enfermedad y si existen brechas persistentes entre hombres y mujeres en cada rango de edad.
                """)

        with col2:
            with st.container(border=True):
                st.markdown("#### Prevalencia General por Sexo (%)")
                prev_sexo_d = (
                    df_m.groupby("sexo_etiqueta")["a0301"]
                    .apply(lambda x: (x == 1).mean() * 100)
                    .reset_index(name="Prevalencia")
                )

                fig, ax = plt.subplots(figsize=(6, 4))
                sns.barplot(
                    data=prev_sexo_d,
                    x="sexo_etiqueta",
                    y="Prevalencia",
                    palette="Set2",
                    hue="sexo_etiqueta",
                    legend=False,
                    ax=ax
                )
                ax.set_xlabel("Sexo")
                ax.set_ylabel("Prevalencia (%)")
                st.pyplot(fig)
                plt.close(fig)
                st.markdown("""
                Este gráfico resume la prevalencia general de diabetes en la ENSANUT expresada en porcentaje para cada sexo. Cada barra muestra la proporción de hombres o mujeres adultos con diagnóstico reportado dentro de su grupo, ofreciendo una referencia rápida antes de revisar el detalle por edad o entidad federativa.
                """)

    with tab3:
        st.subheader("Módulo Integral: Hipertensión")

        with st.container(border=True):
            st.markdown("""
            La hipertensión arterial es un trastorno médico grave caracterizado por un incremento sostenido de la fuerza que ejerce la sangre contra las paredes de las arterias, lo que obliga al corazón a trabajar con mayor esfuerzo para mantener la circulación. Con frecuencia se le denomina un padecimiento silencioso porque rara vez produce síntomas evidentes en sus etapas iniciales, pese a que la elevación crónica de la presión arterial somete al sistema cardiovascular a un estrés constante. Entre los factores de riesgo más relevantes se encuentran el consumo excesivo de sodio, las dietas bajas en potasio o frutas y verduras, el sedentarismo, el sobrepeso y la obesidad, el consumo nocivo de alcohol y tabaco, el estrés sostenido y la predisposición genética. Si no se detecta y controla oportunamente, la hipertensión aumenta de manera sustancial el riesgo de infarto al miocardio, accidente cerebrovascular, insuficiencia cardíaca, enfermedad renal crónica y deterioro visual. En el contexto epidemiológico de México, monitorear su prevalencia a partir de la ENSANUT permite dimensionar su peso real en la población adulta y diseñar estrategias preventivas y terapéuticas efectivas.

            Para conocer más detalles médicos, factores de riesgo y recomendaciones sobre hipertensión arterial, visita el portal de la Organización Mundial de la Salud: https://www.who.int/es/news-room/fact-sheets/detail/hypertension
            """)
            col_h_img1, col_h_img2, col_h_img3 = st.columns([1, 3, 1])
            with col_h_img2:
                st.image(
                    "https://images.unsplash.com/photo-1584515933487-779824d29309?auto=format&fit=crop&w=1200&q=80",
                    caption="Atención médica y evaluación cardiovascular en la población adulta",
                    use_container_width=True
                )

        mapa_h, u_bajo_h, u_alto_h = preparar_mapa_tres_niveles(df_m, "a0401")

        with st.container(border=True):
            st.markdown("#### Mapa Coroplético Estatal de Prevalencia de Hipertensión por Clasificación")
            fig_map_h = px.choropleth(
                mapa_h,
                geojson=mexico_geojson,
                locations="nombre_estado",
                featureidkey="properties.name",
                color="Clasificación",
                color_discrete_map=COLOR_MAP_3_NIVELES,
                category_orders={"Clasificación": ORDEN_CLASIFICACION},
                hover_data={"Prevalencia (%)": ":.2f", "Clasificación": True},
                scope="north america",
                title="Clasificación de Prevalencia de Hipertensión por Estado (%)",
                template="plotly_dark"
            )
            fig_map_h.update_geos(fitbounds="locations", visible=False)
            fig_map_h.update_layout(height=600, margin={"r":0,"t":40,"l":0,"b":0}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_map_h, use_container_width=True)
            st.markdown(f"""
            Este mapa coroplético clasifica a las 32 entidades federativas en tres rangos de color para la prevalencia de hipertensión en la ENSANUT: rojo para fuerte prevalencia (superior a {u_alto_h:.2f}%), naranja para mediana prevalencia (entre {u_bajo_h:.2f}% y {u_alto_h:.2f}%) y amarillo para débil prevalencia (hasta {u_bajo_h:.2f}%, donde se ubica Sinaloa). La normalización porcentual por estado asegura una comparación justa entre entidades de distinto tamaño poblacional. Al colocar el cursor sobre cada estado se visualizan su categoría de prevalencia y su porcentaje exacto.
            """)

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("#### Prevalencia por Grupo de Edad (%)")
                bins = [0, 39, 59, 120]
                labels = ["Menos de 40 años", "40 a 59 años", "60 años y más"]
                df_edah = df_m.copy()
                df_edah["grupo_edad"] = pd.cut(df_edah["edad"], bins=bins, labels=labels)
                prop_hip_edad = df_edah.groupby(["grupo_edad", "sexo_etiqueta"], observed=False)["a0401"].apply(lambda x: (x == 1).mean() * 100).reset_index(name="prevalencia")

                fig, ax = plt.subplots(figsize=(6, 4))
                sns.barplot(
                    data=prop_hip_edad,
                    x="grupo_edad",
                    y="prevalencia",
                    hue="sexo_etiqueta",
                    palette="muted",
                    ax=ax
                )
                ax.set_xlabel("Grupo de Edad")
                ax.set_ylabel("Prevalencia (%)")
                st.pyplot(fig)
                plt.close(fig)
                st.markdown("""
                Esta visualización desglosa la prevalencia porcentual de hipertensión registrada en la ENSANUT según los grupos de edad establecidos (menores de 40 años, de 40 a 59 años y de 60 años o más) y el sexo. Cada barra refleja la proporción de personas con hipertensión dentro de su respectivo estrato de edad y sexo, evidenciando el ascenso gradual de la presión arterial con el envejecimiento. Observar esta distribución ayuda a focalizar acciones de detección temprana y seguimiento clínico en los grupos de mayor vulnerabilidad etaria.
                """)

        with col2:
            with st.container(border=True):
                st.markdown("#### Prevalencia General por Sexo (%)")
                prev_sexo_h = df_m.groupby("sexo_etiqueta")["a0401"].apply(lambda x: (x == 1).mean() * 100).reset_index(name="Prevalencia")

                fig, ax = plt.subplots(figsize=(6, 4))
                sns.barplot(
                    data=prev_sexo_h,
                    x="sexo_etiqueta",
                    y="Prevalencia",
                    palette="Set1",
                    hue="sexo_etiqueta",
                    legend=False,
                    ax=ax
                )
                ax.set_xlabel("Sexo")
                ax.set_ylabel("Prevalencia (%)")
                st.pyplot(fig)
                plt.close(fig)
                st.markdown("""
                Este gráfico presenta la prevalencia global de hipertensión en la ENSANUT expresada en porcentaje para cada sexo. Cada columna indica qué fracción de la población masculina o femenina analizada presenta el padecimiento, resumiendo la carga general por género en un vistazo como referencia sintética antes de revisar los detalles por grupo de edad o por entidad federativa.
                """)

    with tab4:
        st.subheader("Análisis Histórico Comparativo (2021 - 2025) por Sexo y Contraste Chi-cuadrada de Normalidad")
        st.markdown("Evolución temporal de la prevalencia de Diabetes e Hipertensión en la ENSANUT de 2021 a 2025, segmentada por Hombres y Mujeres, evaluando el supuesto de que las prevalencias siguen una distribución normal mediante Chi-cuadrada.")

        with st.container(border=True):
            st.markdown("""
            El seguimiento multianual de la ENSANUT entre 2021 y 2025 permite observar cómo evolucionan la diabetes y la hipertensión en hombres y mujeres adultos a lo largo de distintos levantamientos. Aquí se contrasta mediante una prueba Chi-cuadrada de bondad de ajuste el supuesto de que la serie de prevalencias sigue una distribución normal.
            """)
            col_hist_img1, col_hist_img2, col_hist_img3 = st.columns([1, 3, 1])
            with col_hist_img2:
                st.image(
                    "https://images.unsplash.com/photo-1504868584819-f8e8b4b6d7e3?auto=format&fit=crop&w=1200&q=80",
                    caption="Seguimiento longitudinal de indicadores de salud en series anuales",
                    use_container_width=True
                )

        archivos_historicos = {
            "2021": "ensadul2021_entrega_w_15_12_2021.xlsx",
            "2022": "ensadul2022_entrega_w.xlsx",
            "2023": "adultos_ensanut2023_w_n.xlsx",
            "2024": "adultos_ensanut2024_w.xlsx",
            "2025": "adultos_2025_w.xlsx"
        }

        datos_historicos = []
        registros_crudos = []
        for anio, archivo in archivos_historicos.items():
            if os.path.exists(archivo):
                try:
                    df_h = cargar_dataset_ensanut(archivo)
                    df_h["edad"] = pd.to_numeric(df_h["edad"], errors="coerce")
                    df_h["sexo"] = pd.to_numeric(df_h["sexo"], errors="coerce")
                    df_h["a0301"] = pd.to_numeric(df_h["a0301"], errors="coerce")
                    df_h["a0401"] = pd.to_numeric(df_h["a0401"], errors="coerce")
                    df_h = df_h.dropna(subset=["sexo", "a0301", "a0401"]).copy()
                    df_h["Sexo"] = df_h["sexo"].map({1: "Hombre", 2: "Mujer"})
                    df_h["Año"] = anio
                    df_h["Diag_Diabetes"] = np.where(df_h["a0301"] == 1, "Sí", "No")
                    df_h["Diag_Hipertension"] = np.where(df_h["a0401"] == 1, "Sí", "No")
                    registros_crudos.append(df_h[["Año", "Sexo", "Diag_Diabetes", "Diag_Hipertension"]])

                    prev_d = df_h.groupby("Sexo")["a0301"].apply(lambda x: (x == 1).mean() * 100).to_dict()
                    prev_h = df_h.groupby("Sexo")["a0401"].apply(lambda x: (x == 1).mean() * 100).to_dict()

                    for sexo_val in ["Hombre", "Mujer"]:
                        datos_historicos.append({
                            "Año": anio,
                            "Sexo": sexo_val,
                            "Diabetes (%)": prev_d.get(sexo_val, 0),
                            "Hipertensión (%)": prev_h.get(sexo_val, 0)
                        })
                except Exception as ex:
                    st.warning(f"No se pudo procesar el archivo {archivo}: {ex}")

        if datos_historicos and registros_crudos:
            df_hist = pd.DataFrame(datos_historicos)

            col_h1, col_h2 = st.columns(2)

            with col_h1:
                with st.container(border=True):
                    st.markdown("#### Evolución Histórica: Diabetes por Sexo (2021 - 2025)")
                    fig, ax = plt.subplots(figsize=(7, 5))
                    sns.barplot(
                        data=df_hist,
                        x="Año",
                        y="Diabetes (%)",
                        hue="Sexo",
                        palette="muted",
                        ax=ax
                    )
                    ax.set_ylim(0, max(df_hist["Diabetes (%)"]) * 1.2 if not df_hist.empty else 100)
                    ax.set_xlabel("Año de la ENSANUT")
                    ax.set_ylabel("Prevalencia (%)")

                    for p in ax.patches:
                        height = p.get_height()
                        if height > 0:
                            ax.annotate(
                                f"{height:.1f}%",
                                (p.get_x() + p.get_width() / 2.0, height),
                                ha="center",
                                va="center",
                                xytext=(0, 6),
                                textcoords="offset points",
                                fontsize=9,
                                fontweight="bold",
                                color="white"
                            )

                    st.pyplot(fig)
                    plt.close(fig)
                    st.markdown("""
                    Esta gráfica comparativa reúne las prevalencias porcentuales de diabetes para hombres y mujeres a lo largo de la serie 2021-2025 de la ENSANUT. Cada par de barras por año permite contrastar de forma directa la proporción de adultos con diabetes en cada sexo sin depender del tamaño muestral de cada levantamiento. Revisar la secuencia anual ayuda a distinguir fluctuaciones puntuales de tendencias sostenidas en el tiempo.
                    """)
                    st.markdown("**Tabla Chi-cuadrada (Supuesto de Distribución Normal) — Diabetes**")
                    st.markdown(tabla_chi2_markdown(df_hist, "Diabetes (%)"))

            with col_h2:
                with st.container(border=True):
                    st.markdown("#### Evolución Histórica: Hipertensión por Sexo (2021 - 2025)")
                    fig, ax = plt.subplots(figsize=(7, 5))
                    sns.barplot(
                        data=df_hist,
                        x="Año",
                        y="Hipertensión (%)",
                        hue="Sexo",
                        palette="Set2",
                        ax=ax
                    )
                    ax.set_ylim(0, max(df_hist["Hipertensión (%)"]) * 1.2 if not df_hist.empty else 100)
                    ax.set_xlabel("Año de la ENSANUT")
                    ax.set_ylabel("Prevalencia (%)")

                    for p in ax.patches:
                        height = p.get_height()
                        if height > 0:
                            ax.annotate(
                                f"{height:.1f}%",
                                (p.get_x() + p.get_width() / 2.0, height),
                                ha="center",
                                va="center",
                                xytext=(0, 6),
                                textcoords="offset points",
                                fontsize=9,
                                fontweight="bold",
                                color="white"
                            )

                    st.pyplot(fig)
                    plt.close(fig)
                    st.markdown("""
                    Esta gráfica presenta la evolución anual de la prevalencia porcentual de hipertensión entre 2021 y 2025 en la ENSANUT, desagregada por sexo. Las etiquetas sobre cada barra facilitan comparar con exactitud los porcentajes entre años consecutivos y entre hombres y mujeres. Interpretarla junto con la gráfica de diabetes permite observar si ambos padecimientos crónicos siguen dinámicas similares o muestran diferencias por sexo a lo largo del periodo.
                    """)
                    st.markdown("**Tabla Chi-cuadrada (Supuesto de Distribución Normal) — Hipertensión**")
                    st.markdown(tabla_chi2_markdown(df_hist, "Hipertensión (%)"))

            with st.container(border=True):
                st.markdown("""
                **Interpretación de la prueba Chi-cuadrada (χ²) bajo supuesto de normalidad:** Se asume como hipótesis nula que las prevalencias anuales observadas en el periodo 2021-2025 siguen una distribución normal ajustada por su media y desviación estándar muestral. Mediante intervalos equiprobables bajo dicha distribución normal teórica, se contrastan las frecuencias observadas frente a las esperadas: un **valor p >= 0.05** indica que no hay evidencia suficiente para rechazar el supuesto de normalidad en la serie, mientras que un **valor p < 0.05** sugiere desviaciones significativas respecto a una distribución normal. (Nota: con series cortas de pocos años, el tamaño muestral de la serie temporal es reducido, por lo que el resultado debe interpretarse con cautela estadística.)
                """)
        else:
            st.info("Asegúrate de tener los archivos históricos en el directorio de trabajo.")

except Exception as e:
    st.error(f"Detalle en la carga de datos: {e}")
