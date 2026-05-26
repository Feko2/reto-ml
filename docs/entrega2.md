Filosofía de esta Entrega
"Todos los modelos están equivocados, pero algunos son útiles" ,George Box

Ya encontraron su pregunta intrigante. Ahora viene la parte divertida y frustrante: intentar capturar ese fenómeno con datos y métodos. Esta entrega no busca EL modelo perfecto ni EL resultado más impresionante. Busca que experimenten con diferentes formas de pensar sobre su problema, que descubran qué funciona y qué no, y que aprendan más sobre su fenómeno en el proceso.

Una Advertencia que No Pueden Ignorar
Con 41 participantes y ~1,200 segundos por participante, tienen potencialmente ~49,200 "observaciones" si tratan cada segundo como independiente. 

Cada participante genera una serie temporal autocorrelacionada. Los segundos dentro de una tarea no son independientes. Los participantes difieren sistemáticamente entre sí. Si ignoran esto (por ejemplo, calculando una correlación de Pearson tratando cada segundo como observación independiente) obtendrán p-values artificialmente pequeños, intervalos de confianza engañosamente estrechos, y conclusiones que no replican.

La unidad de análisis correcta depende de su pregunta, pero nunca puede ser simplemente "cada segundo de cada participante mezclados en un solo vector". Su diseño metodológico debe abordar explícitamente: dependencia temporal (autocorrelación dentro de series), anidamiento (segundos dentro de tareas dentro de participantes), y heterogeneidad individual (diferencias basales entre participantes).

PARTE 1: Del Fenómeno al Formalismo
Antes de codificar cualquier cosa, necesitan pensar profundamente sobre la naturaleza de su pregunta y traducirla a decisiones metodológicas concretas.

Ejercicios de Traducción
Según la naturaleza de su pregunta, reflexionen sobre lo que aplique:

Si su pregunta involucra relaciones temporales entre modalidades: ¿La relación es instantánea o hay retrasos (lags)? ¿Es la misma para todos los participantes? ¿Es lineal en alguna transformación? ¿Tiene sentido buscarla segundo a segundo o por tarea completa?

Si su pregunta involucra estados emocionales o cognitivos: ¿Los estados son discretos o continuos? ¿Las transiciones entre estados tienen memoria o son markovianas? ¿Hay estados latentes que no observan directamente? ¿Qué modalidad(es) los capturan mejor?

Si su pregunta involucra predicción de autoreportes: ¿Qué horizonte temporal tiene sentido? ¿La predicción debe ser puntual o probabilística? ¿Hay estructura jerárquica (participante → tarea → momento)? ¿Qué información del pasado es relevante?

Si su pregunta involucra patrones multimodales: ¿El patrón es determinístico con ruido o inherentemente estocástico? ¿Existe en el dominio temporal, frecuencial, o ambos? ¿Qué hace que un patrón sea "significativo" vs ruido?

Entregable: "Manifiesto de Modelado" (aprox 1 página)
Este manifiesto debe contener cuatro cosas:

Declaración de supuestos sobre su fenómeno. Cuando digo "modelo" no me refiero solo a la lista de herramientas de Machine Learning, sino al modelado general del problema. Si deciden modelar cierta variable con alguna distribución, están asumiendo que esa variable tiene el mismo soporte que la distribución y satisface sus propiedades matemáticas. Si deciden agregar por tarea, están asumiendo que la dinámica intra-tarea no es informativa. Háganlo explícito.

Justificación de qué ignorarán (y por qué está bien ignorarlo). Un modelo es una simplificación de la realidad. Tal vez deciden que su modelo no va a considerar el estrés inicial de los participantes, o que van a tratar las meditaciones como baseline equivalente. Cada simplificación tiene consecuencias; nómbrenlas.

Criterios de éxito. ¿Qué considerarán un modelo "útil"? ¿Están explicando o prediciendo? No es lo mismo. Un modelo que predice bien pero no se puede interpretar responde preguntas distintas a uno que explica relaciones con precisión moderada.

Métricas específicas que capturan lo que les importa. Las métricas de evaluación son muy específicas. Un accuracy no dice lo mismo que un recall, y puede ser que en algunos casos convenga más una que la otra... o ninguna. Justifiquen que lo que están usando para medir en efecto mide lo que creen que mide. Si su pregunta es sobre latencias temporales, ¿qué métrica captura "el lag es consistente entre participantes"? Si es sobre clasificación con clases desbalanceadas, ¿por qué AUC y no accuracy?

Decisiones Metodológicas Clave
Además del manifiesto, necesitan documentar las decisiones que afectan la validez de todo lo que sigue. No como checklist, sino como argumentación razonada:

¿Qué participantes y tareas incluyen? Si excluyen casos, justifiquen. Si incluyen todos, justifiquen también (¿no hay datos de calidad cuestionable?).

¿Cómo manejan datos faltantes? Caractericen el missingness por modalidad. ¿Imputan, eliminan, o ignoran? ¿Qué suponen sobre el mecanismo de pérdida de datos?

¿Cómo normalizan? Esta decisión es crítica y debe alinear con su pregunta. Si su pregunta es "¿participantes difieren en magnitud de arousal?", z-score intra-participante destruye exactamente la señal que buscan. Si su pregunta es "¿el patrón temporal difiere entre tareas?", z-score preserva la señal relevante. Elijan con intención, no por default.

¿Contra qué comparan? Todo resultado necesita un punto de referencia. ¿Correlación sin lags? ¿Clasificador que siempre predice la clase mayoritaria? ¿Permutación aleatoria? Sin baseline, no pueden saber si su resultado es impresionante o trivial.

Para cada decisión: expliciten qué ganan, qué pierden, y qué alternativa razonable descartaron.

PARTE 2: Experimentación con Modelos
La Misión
Implementar AL MENOS DOS aproximaciones fundamentalmente diferentes. No dos variantes del mismo modelo, sino dos formas distintas de pensar el problema.

Estructura para Cada Aproximación
2.1 Modelo Baseline (El Ingenuo Inteligente)

Empiecen con algo simple pero no trivial. Podría ignorar estructura temporal, asumir independencia, o ser lineal. PERO debe capturar algo esencial de su fenómeno. Documenten: por qué es un baseline razonable, qué aspectos del fenómeno captura e ignora, resultados e interpretación.

2.2 Modelo Principal (Su Apuesta)

El modelo que realmente creen que podría funcionar. Puede ser más complejo, debe respetar la estructura de sus datos, y debe alinearse con su teoría.

Ejemplos de Pares Contrastantes para el NPFC-Test
Para latencias temporales entre modalidades:

Correlación cruzada con lags (asume linealidad, estacionariedad) vs Dynamic Time Warping (permite alineación no-lineal)
Lag fijo por participante vs Granger causality (direccionalidad temporal)
Para relaciones entre modalidades:

CCA / correlación canónica (lineal) vs Mutual Information (no-lineal)
Regresión directa (EDA predice autoreporte) vs Modelo gráfico (estructura de dependencias)
Para clasificación de estados/tareas:

Mixture Model (no supervisado, busca estructura latente) vs Random Forest (supervisado, discrimina tareas conocidas)
Modelo individual por participante vs Modelo jerárquico (población → individuo)
Para predicción de autoreportes:

Regresión lineal múltiple (interpretable, un coeficiente por feature) vs Random Forest + SHAP (captura interacciones, requiere explicabilidad post-hoc)
Qué Reportar de Cada Aproximación
Para cada modelo, cuenten la historia completa: Intención -> Implementación -> Realidad.

Intención: ¿Qué captura este modelo que los otros no? ¿Qué hipótesis está testeando? ¿Qué predicen que encontrarán si su teoría es correcta?

Implementación: Especificación técnica suficiente para replicar (algoritmo, biblioteca, hiperparámetros clave, estrategia de validación). No un manual de usuario, sino lo que otro investigador necesitaría.

Realidad: Resultados cuantitativos con incertidumbre (intervalos de confianza, distribución bootstrap, o al menos desviación estándar). Visualizaciones que muestren comportamiento, no solo métricas. Y la pregunta crucial: ¿se cumplen los supuestos del método? Si no, ¿qué implica?

Interpretación científica: No solo "r = 0.34", sino qué significa ese 0.34 para su pregunta de investigación. ¿Es consistente con la teoría? ¿Sorprende? ¿Qué no puede explicar?

Advertencias Críticas
Sobre n = 41: Con 41 participantes, métodos muy complejos son difíciles de justificar (overfitting casi garantizado). Si usan redes neuronales profundas o XGBoost con muchos features, deben ser muy conservadores con la interpretación y comparar siempre con un baseline simple.

Sobre interpretabilidad: Si su objetivo es entender relaciones (no solo predecir), NO usen métodos de caja negra sin herramientas de explicabilidad (SHAP, importancia por permutación). Un modelo con AUC = 0.95 que no pueden interpretar no tiene valor científico para una pregunta de comprensión.

Sobre validación: Si hacen train/test split, respeten la estructura de participantes (todo de un participante en un solo set). Si n es demasiado pequeño para split, usen leave-one-participant-out o bootstrap.

PARTE 3: Análisis de Fallas y Aprendizajes
La Misión
Los fracasos a veces son más informativos que los éxitos. Documenten exhaustivamente qué NO funcionó.

3.1 Museo de Fracasos
Dediquen una sección completa a lo que no funcionó. Mínimo 2-3 experimentos fallidos, documentados con honestidad:

¿Qué intentaron y por qué parecía prometedor?
¿Qué esperaban encontrar?
¿Qué obtuvieron en su lugar? (con evidencia de que no es bug de implementación)
¿Por qué creen que falló?
¿Qué aprendieron sobre los datos o el fenómeno?
Categorías comunes de fracasos informativos: método que asume supuesto violado por los datos; señal débil enmascarada por ruido (r predicho existe pero es indetectable con n = 41); heterogeneidad que oculta estructura (efecto opuesto en subgrupos se cancela en promedio); método correcto aplicado a pregunta equivocada.

3.2 Análisis Comparativo
NO solo una tabla de métricas. En lugar de eso:

Análisis de Casos. Muestren 3 ejemplos específicos donde los modelos difieren dramáticamente. ¿Qué características de esos casos causan la diferencia? ¿Cuál modelo tiene "razón" (si alguno)?

Modos de Falla. ¿Cada modelo falla de manera diferente? ¿Hay participantes o tareas donde todo falla? ¿Los errores son sistemáticos o aleatorios? Si son sistemáticos, ¿qué revelan?

Trade-offs. Interpretabilidad vs performance, complejidad vs robustez, generalización vs ajuste. ¿Qué ganan y qué pierden con cada aproximación?

Robustez. ¿Sus conclusiones sobreviven a decisiones metodológicas alternativas razonables? Prueben al menos 2-3 variaciones (otra ventana de suavizado, otra estrategia de normalización, exclusión de outliers) y reporten si el resultado cambia cualitativamente. Si cambiar la ventana de suavizado invierte su conclusión, esa conclusión era frágil.

3.3 Insights sobre el Fenómeno
Lo más importante: ¿Qué aprendieron sobre su pregunta original?

¿El fenómeno es más complejo de lo que pensaban?
¿Necesitan replantear o refinar la pregunta?
¿Qué aspecto del fenómeno sigue sin capturarse?
¿Surgieron nuevas preguntas?
¿Descubrieron limitaciones fundamentales del dataset para responder su pregunta?
Si sus hallazgos son correctos, ¿qué implicarían para el diseño de sistemas de learning analytics o emotion recognition?
¿Qué NO deberían hacer con estos hallazgos? (usos inapropiados, sobre-generalización)
ESTRUCTURA DEL REPORTE (6-8 páginas)
Narrativa Sugerida: "El Viaje del Modelador"
Acto I: Del Fenómeno al Formalismo

Recapitulación breve de su pregunta (2-3 párrafos, no reescribir Entrega 1)
Su "Manifiesto de Modelado"
Decisiones metodológicas clave con justificación
Por qué eligieron estos modelos específicos
Acto II: Los Experimentos

Historia del Baseline: Intención -> Implementación -> Realidad
Historia del Modelo Principal: Intención -> Implementación -> Realidad
Historia del Modelo Alternativo: Intención -> Implementación ->Realidad
Visualizaciones que muestren comportamiento, no solo métricas
Acto III: Las Lecciones

Museo de fracasos (celebren los errores instructivos)
Comparación profunda entre aproximaciones (más allá de tablas)
Análisis de robustez (¿conclusiones sobreviven a variaciones?)
Lo que el modelado les enseñó sobre su fenómeno
Limitaciones honestas e implicaciones
Epílogo: Hacia Adelante 

¿Qué aproximación llevarán adelante y por qué?
¿Qué modificaciones necesita?
¿Cambió o se refinó su pregunta de investigación?
Referencias (no cuentan en el límite de páginas)

Lo Que Distingue una Entrega Sobresaliente
Una entrega competente implementa modelos correctamente y reporta métricas. Una entrega sobresaliente demuestra:

Pensamiento metodológico profundo. No solo "aplicamos método X", sino "elegimos método X porque asume Y, que es plausible para estos datos dado Z; método alternativo W asume A, que es violado." Anticipan consecuencias de decisiones antes de ver resultados.

Honestidad científica radical. Reportan fracasos prominentemente, no escondidos en apéndices. Cuando un resultado sorprende, exploran si es artefacto antes de interpretarlo. Distinguen afirmaciones fuertes ("encontramos lag de 2.4s, consistente con teoría") de tentativas ("datos son consistentes con hipótesis X, pero alternativa Y no puede descartarse"). Nunca afirman causalidad de diseño correlacional.

Interpretación que va más allá de lo obvio. No solo "encontramos correlación de 0.34", sino qué significa para la comprensión del fenómeno, cómo se compara con literatura previa, y qué no puede explicar.

Documentación de proceso, no solo resultados. Callejones sin salida documentados. Decisiones con rastro ("elegimos ventana de 3s después de probar 1s y 5s"). El lector puede reconstruir no solo qué hicieron sino por qué.

Advertencias Prácticas
Esto NO Es una Competencia de Kaggle
Un modelo con AUC = 0.95 que no se puede interpretar y cuyos resultados no son robustos a decisiones alternativas no tiene valor científico. El objetivo no es el mejor modelo; el objetivo es responder su pregunta con evidencia rigurosa.

Sobre Trabajo en Equipo
Dividan trabajo pero aseguren coherencia. Un documento donde Parte 1 dice "normalizamos con z-score" y Parte 2 usa valores absolutos es inaceptable. Cada sección debe ser leída por al menos otro miembro del equipo.

Al final de esta entrega, deben tener los elementos centrales de Metodología, Resultados y Discusión de su paper. La Entrega siguiente es síntesis y comunicación; si no tienen análisis sólido aquí, no hay nada que sintetizar.

Preguntas Frecuentes
¿Qué hacemos si nada funciona bien? "Funcionar bien" significa "revelar algo sobre el fenómeno", no obtener r > 0.80. Si todas las aproximaciones muestran señal débil, eso es un hallazgo legítimo. Documéntenlo rigurosamente.

¿Podemos cambiar nuestra pregunta? Pueden refinar o ajustar alcance con justificación explícita y aprobación del instructor. Documenten el cambio: pregunta original, qué descubrieron, pregunta refinada.

¿Las figuras cuentan en el límite de páginas? Sí. Elijan las más informativas. Material de soporte puede ir en apéndice o en los notebooks.

¿Qué si descubrimos un error en Entrega 1? Corríjanlo. Documenten qué estaba mal y qué cambió. Errores descubiertos y corregidos son proceso científico normal.

Nota Final
Esta entrega es el corazón técnico del proyecto. Aquí es donde la pregunta conceptual se encuentra con la realidad de los datos.

Muchos equipos caen en la trampa de buscar "el resultado que funciona" y construir narrativa alrededor. Investigadores maduros entienden que el proceso de exploración metodológica es el hallazgo: entender por qué un método falla revela tanto como por qué otro funciona; documentar qué no funcionó protege al campo de repetir errores; reconocer limitaciones honestamente es lo que permite a otros construir sobre su trabajo.

Al final de esta entrega, deberían poder sentarse frente a un investigador senior y defender cada decisión, no "porque vimos un tutorial" ni "porque da el mejor R^2", sino "porque este método captura la dinámica que mi pregunta requiere, aunque asume estacionariedad que es cuestionable, por lo que complemento con análisis de robustez."

Ese nivel de pensamiento es lo que separa hacer análisis de datos de hacer ciencia.