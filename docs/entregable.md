El Propósito de Esta Entrega
Esta entrega NO se trata de un simple análisis exploratorio de datos...como ya están en último semestre, les estamos pidiendo una investigación científica preliminar.

Hacer análisis exploratorio de datos no es ponerme la media y la varianza de las 57 columnas del dataset...es empezar a plantear preguntas. Les recomiendo mucho leer el Capítulo 10 del libro de Hadley Wickham https://r4ds.hadley.nz/EDA.html

En general, este reto no se trata de tirarle 15 modelos al dataset en Semana 9 y quedarse con el que tenga mayor accuracy y luego inventarse una introducción y revisión de literatura que lo justifique. La investigación científica no funciona así... es justo al revés. La pregunta viene primero, informada por teoría y por familiaridad profunda con el fenómeno. El método viene después, como respuesta a esa pregunta. Como dijo Einstein (y esto sí lo dijo): "it is the theory which decide what you can measure"

Al final de esta entrega deben poder defender:

Qué pregunta van a responder y por qué esa pregunta importa al campo
Qué sabemos ya sobre esa pregunta y dónde está el vacío que van a llenar
Qué evidencia preliminar de los datos sugiere que su pregunta es viable y relevante
Qué NO van a poder responder con estos datos y por qué
COMPONENTE 1: Revisión de Literatura y Posicionamiento (40%)
Objetivo
Demostrar dominio del estado del arte en affective computing, multimodal learning analytics y assessment emocional, y articular con precisión dónde se posiciona su trabajo.

Qué hacer
1. Revisión sistemática (no exhaustiva) de literatura
Buscar y sintetizar 8-12 fuentes académicas relevantes, con prioridad en:

Artículos de journals peer-reviewed sobre affective computing, multimodal learning analytics, o emoción en contextos de aprendizaje
Meta-análisis o revisiones sistemáticas del campo
Estudios sobre sincronización temporal en datos multimodales
El paper original del dataset (Morán-Mirabal et al., 2025), lectura obligatoria
Marcos teóricos principales a conocer:

Control-Value Theory of Achievement Emotions (Pekrun, 2006)
Predicción: emociones de logro surgen de evaluaciones de control y valor
Aplicación: ¿las tareas del NPFC-Test evocan emociones predictibles por teoría?
Cognitive Load Theory (Sweller, 1988; Paas & van Merriënboer, 1994)
Predicción: carga cognitiva afecta procesamiento y puede medirse fisiológicamente
Aplicación: ¿la tarea matemática genera patrones fisiológicos consistentes con carga cognitiva?
Self-Regulated Learning y Metacognición (Zimmerman, 2000; Azevedo & Gašević, 2019)
Predicción: estados metacognitivos correlacionan con patrones neurofisiológicos
Aplicación: ¿los autoreportes de concentración reflejan actividad cerebral medida?
Multimodal Learning Analytics (Blikstein & Worsley, 2016; Giannakos et al., 2020)
Predicción: diferentes modalidades capturan dimensiones complementarias del aprendizaje
Aplicación: ¿convergencia o divergencia entre señales en el NPFC-Test?
Affective Computing y Emotion Recognition (Picard, 2000; Calvo & D'Mello, 2010)
Predicción: estados emocionales tienen firmas multimodales detectables
Aplicación: ¿los algoritmos faciales capturan lo mismo que autoreportes?
Embodied Cognition y Respuesta Autonómica (Kreibig, 2010; Barrett, 2017)
Predicción: emociones discretas tienen patrones fisiológicos específicos
Aplicación: ¿las tareas de escritura emocional producen respuestas EDA diferenciables?
Temporal Dynamics en Señales Fisiológicas (Dawson et al., 2007; Boucsein, 2012)
Predicción: cada modalidad tiene latencias características de respuesta
Aplicación: ¿la sincronización a 1 Hz del dataset enmascara dinámicas temporales críticas?
2. Identificación de vacíos y tensiones
La revisión de literatura no es un resumen. Es un mapa del territorio intelectual que identifica:

Consensos robustos: ¿Qué sabemos con alta certeza? (ej: EDA refleja arousal, no valencia)
Tensiones sin resolver: ¿Dónde hay desacuerdo? (ej: ¿alpha aumenta o disminuye durante concentración?)
Limitaciones metodológicas recurrentes: ¿Qué no han podido hacer otros estudios? (ej: fusión temporal en datasets multimodales)
Contextos poco estudiados: ¿Qué falta en ambientes naturalistas de evaluación? ¿En datasets con múltiples algoritmos de codificación facial simultáneos? ¿En protocolos largos (20 min) vs cortos (5 min)?
3. Posicionamiento preliminar
Redactar un contribution statement de 1-2 párrafos que articule:

"Este trabajo se posiciona en [espacio del conocimiento]. A diferencia de [literatura existente que hace X], nosotros [hacemos Y]. Esto permite [contribución específica al campo]."

Este posicionamiento puede evolucionar, pero debe estar presente desde ahora.

Entregables específicos
Sección del documento (máximo 3 páginas):

Síntesis temática de literatura (NO cronológica, NO paper por paper)
Tabla de marcos teóricos:
Marco Teórico	Predicción Central	Variables Clave en NPFC-Test	Evidencia Disponible	Limitaciones Reconocidas
Pekrun (2006) Control-Value Theory	Emociones surgen de evaluaciones de control/valor	Autoreportes de alerta, disfrute, demanda; expresiones faciales durante tareas	Self-reports cada bloque; facial continuo	Solo valencia/arousal, no emociones discretas de logro
Sweller (1988) Cognitive Load	Carga cognitiva altera recursos fisiológicos	Frecuencia cardíaca, EDA, Alpha durante tarea matemática	BVP→HR, EDA 1Hz, Alpha absoluto	Sin medida de carga intrínseca vs extrínseca
Kreibig (2010) Autonomic Specificity	Emociones discretas tienen firmas autonómicas específicas	EDA, HR durante videos emocionales y tareas de escritura	EDA, BVP en µS y bpm	Latencias de respuesta no modeladas explícitamente
...	...	...	...	...
 (Mínimo 3 marcos teóricos, pueden agregar hasta 7)

Identificación explícita de 2-3 vacíos o tensiones que su trabajo podría abordar
Contribution statement preliminar
Criterios de evaluación
Profundidad de comprensión teórica (15%): ¿Captaron matices, limitaciones, contextos de aplicabilidad de cada teoría?
Calidad de fuentes (10%): Papers de alto impacto (journals IEEE, ACM, Frontiers; conferencias ACII, CHI), no blogs ni Wikipedia
Pensamiento crítico sobre aplicabilidad (10%): ¿Reconocen cuándo teorías desarrolladas en laboratorio pueden no aplicar a este contexto naturalista?
Claridad del posicionamiento (5%): ¿Se entiende qué van a aportar que la literatura no tiene?
 

COMPONENTE 2: Exploración Estratégica e Identificación de Fenómenos (45%)
Objetivo
Desarrollar familiaridad profunda con el dataset mediante exploración guiada por teoría para identificar fenómenos que merezcan investigación rigurosa.

Lo que NO es este componente
NO es generar 50 gráficas de todas las variables vs todas las demás
NO es calcular df.describe() de cada modalidad sin interpretación
NO es aplicar modelos predictivos todavía
NO es ignorar la literatura y "dejar que los datos hablen"
NO es reportar "hay variabilidad entre participantes" como hallazgo
Lo que SÍ es este componente
Una exploración estratégica, guiada por las siguientes preguntas de investigación derivadas del paper de Morán-Mirabal et al.:

Fenómeno 1: Asincronía Temporal entre Modalidades
Pregunta guía:
¿Las latencias de respuesta diferentes entre EEG (~ms), facial (~250ms), y EDA (~1-3s) generan patrones de (des)sincronización que oscurecen relaciones reales entre modalidades?

Fundamento teórico:
La literatura de psicofisiología (Dawson et al., 2007; Boucsein, 2012) documenta que cada modalidad tiene latencias características. Una microexpresión facial puede aparecer y desaparecer mientras el EDA apenas está comenzando su rampa de ascenso. El dataset NPFC-Test sincroniza todo a 1 Hz y lo trata como simultáneo.

Análisis guía:

Inspección de series temporales:
Seleccionar 2-3 participantes y 1-2 tareas con estímulos discretos identificables (ej: inicio de video emocional, transición a tarea matemática)
Graficar EEG (Alpha), facial (probabilidad de emoción dominante), y EDA en el mismo eje temporal con resolución de 1s
Identificar: ¿cuándo aparece la primera señal de cambio en cada modalidad?
Análisis de correlación con lags:
Calcular correlación cruzada entre pares de señales (EDA vs facial happiness, Alpha vs EDA) con lags de -5s a +5s
Identificar: ¿existe lag óptimo donde correlación se maximiza? ¿Es consistente entre participantes?
Comparación agregada vs serie temporal:
Calcular correlación entre modalidades usando: (a) promedios por tarea completa, (b) series temporales completas
Identificar: ¿cambian las conclusiones sobre relación entre modalidades según nivel de agregación?
Lo que buscan:

Evidencia de que la sincronización a 1 Hz puede estar mezclando señal de diferentes momentos cognitivos
Identificación de lags sistemáticos entre modalidades
Implicaciones para fusión multimodal: ¿necesitan modelar latencias explícitamente?
Fenómenos contraintuitivos: ¿correlaciones que desaparecen al considerar lags?
Hallazgos esperables:

EDA debería tener pico 2-3s después del pico facial/EEG en respuesta a estímulos emocionales
Si NO observan esto, es igualmente informativo: ¿por qué no?
Fenómeno 2: Desacuerdos Sistemáticos entre Algoritmos Faciales
Pregunta guía:
¿Los desacuerdos entre ResMaskNet (probabilidades continuas) y SVM (decisiones binarias) son aleatorios o sistemáticos, y qué revelan sobre la calidad de señal facial?

Fundamento teórico:
En emotion recognition, diferentes modelos pueden clasificar la misma expresión de manera distinta debido a: diferencias arquitectónicas, datos de entrenamiento, o genuina ambigüedad expresiva del participante. El desacuerdo puede ser información, no ruido.

Análisis guía:

Caracterización de desacuerdos:
Para cada frame donde SVM asigna emoción E, calcular probabilidad que ResMaskNet asigna a E
Crear matriz de confusión: SVM predice X, ResMaskNet da máxima probabilidad a Y
Cuantificar: ¿en qué % de frames hay desacuerdo? ¿varía por emoción?
Análisis por participante:
Calcular "índice de ambigüedad" por participante: proporción de frames con desacuerdo
Identificar: ¿hay participantes consistentemente ambiguos vs consistentemente claros?
Examinar: ¿características demográficas (género, uso de lentes) predicen ambigüedad?
Análisis por tarea:
Comparar tasa de desacuerdo entre tareas (meditación vs video emocional vs escritura enojo)
Identificar: ¿hay tareas donde la señal facial es inherentemente más ambigua?
Validación con autoreporte:
Para participantes con alta concordancia algoritmos: ¿su autoreporte de valencia alinea mejor con facial?
Para participantes con alta discordancia: ¿su autoreporte es menos predictible por facial?
Lo que buscan:

Evidencia de que desacuerdo no es aleatorio sino estructurado
Identificación de subpoblaciones o momentos de alta ambigüedad expresiva
Potencial uso de desacuerdo como feature: señal de supresión expresiva o estados emocionales mixtos
Implicaciones: ¿cuál algoritmo "confiar" es la pregunta equivocada?
Fenómeno 3: Supresión Expresiva bajo Observación
Pregunta guía:
¿Hay evidencia de que participantes modulan su expresión facial porque saben que están siendo grabados, y cómo contamina esto las conclusiones sobre estados emocionales internos?

Fundamento teórico:
La literatura de display rules (Ekman, 1972) y expressive suppression (Gross & Levenson, 1997) documenta que individuos suprimen expresión facial en contextos de evaluación. En contexto académico-institucional, esto puede ser particularmente marcado.

Análisis guía:

Comparación facial vs autoreporte:
Calcular correlación entre valencia autoreportada y probabilidad de happy/sad facial, por participante
Identificar: ¿hay participantes con correlación cercana a 0 a pesar de reportar emociones intensas?
Estos serían candidatos a supresión expresiva
Patrones de neutralidad:
Calcular proporción de tiempo que cada participante muestra "neutral" facial durante video emocional
Comparar con autoreporte de disfrute: alta neutralidad + alto disfrute = posible supresión
Análisis fisiológico como validación:
Para participantes con baja expresividad facial pero altos autoreportes emocionales:
¿Muestran EDA elevado consistente con arousal emocional?
Patrón: baja expresión facial + alto EDA + autoreporte emocional = evidencia de disociación facial-fisiológica
Comparación entre tareas:
¿La expresividad facial es menor en tareas académicas (matemática) vs tareas afectivas (video)?
¿Esto sugiere mayor modulación en contextos de evaluación percibida?
Lo que buscan:

Cuantificación de disociación expresión-experiencia
Identificación de participantes "supresores"
Implicaciones metodológicas: ¿facial es medida de emoción o de presentación?
Limitaciones para modelos de emotion recognition entrenados en expresiones naturales
Fenómeno 4: Tarea Matemática sin Desempeño Observable
Pregunta guía:
¿Podemos inferir desempeño cognitivo (éxito vs bloqueo) en la tarea matemática a partir de las señales disponibles, dado que no tenemos registro de aciertos/errores?

Fundamento teórico:
Cognitive Load Theory predice que carga productiva (progreso en tarea) vs carga no productiva (frustración por bloqueo) tienen firmas fisiológicas diferentes. Literatura de HRV (Hjortskov et al., 2004) sugiere que variabilidad cardíaca disminuye durante carga cognitiva exitosa.

Análisis guía:

Identificación de patrones temporales:
Examinar evolución temporal de Alpha durante el 1 minuto de tarea matemática
¿Hay participantes con Alpha estable vs Alpha que fluctúa erráticamente?
Hipótesis: fluctuaciones erráticas = posibles reinicios mentales por errores
Análisis de EDA y frecuencia cardíaca:
Calcular: nivel medio y variabilidad de EDA durante tarea matemática
EDA alto + HR alto = posible ansiedad/frustración
EDA moderado + HR estable = posible flow/concentración productiva
Clustering de participantes:
Usar features de señales durante tarea matemática para identificar clusters
¿Emergen 2-3 grupos con patrones distintos?
Validar clusters con autoreporte de demanda cognitiva
Comparación con línea base:
Comparar Alpha/EDA/HR durante matemática vs meditación inicial
Calcular "delta cognitivo": cambio respecto a línea base
¿El delta predice autoreporte de demanda?
Lo que buscan:

Evidencia de heterogeneidad en respuesta a carga cognitiva
Posible inferencia de desempeño a partir de señales (limitation: no ground truth)
Implicaciones: ¿qué significa "carga cognitiva" si no sabemos si hubo aprendizaje?
Fenómeno 5: Tareas de Escritura - Contenido Emocional vs Carga Cognitiva
Pregunta guía:
¿Las tareas de escritura (amor, odio, enojo) evocan diferencias emocionales detectables, o la carga cognitiva idéntica de escribir enmascara las diferencias afectivas?

Fundamento teórico:
Escritura sobre experiencias emocionales tiene efectos documentados en arousal (Pennebaker, 1997). Sin embargo, la tarea motora y cognitiva (recuperación de memoria, producción de texto) es constante. ¿Qué domina la señal?

Análisis guía:

Comparación de medias por tarea:
Calcular estadísticos de EDA, facial (happy, anger, sad), Alpha durante cada tarea de escritura
Pruebas: ¿difieren significativamente entre tareas amor/odio/enojo?
Esperable: si no difieren mucho, carga cognitiva domina
Análisis de valencia facial:
Durante escritura "amor": ¿mayor probabilidad de happy?
Durante escritura "enojo": ¿mayor probabilidad de anger?
Calcular: proporción de participantes que muestran emoción congruente con contenido
Análisis temporal dentro de tarea:
¿La señal emocional aparece al inicio (evocación del recuerdo) pero desaparece durante escritura?
Comparar primeros 15s vs últimos 15s de cada tarea de escritura
Autoreporte como validación:
Comparar valencia autoreportada post-tarea
¿Es consistente con contenido (amor=positivo, enojo=negativo)?
Si autoreporte muestra diferencias pero señales no: ¿qué explica la disociación?
Lo que buscan:

Límites de detección emocional en tareas con alta carga cognitiva concurrente
Evidencia de que "nombrar" una emoción en diseño experimental no garantiza evocarla
Implicaciones para diseño de estudios: pureza de manipulación emocional
Fenómeno 6: (Opcional pero Recomendado) Estado Inicial y Línea Base
Pregunta guía:
¿El 48% de participantes que llegó "un poco estresado" muestra patrones diferentes durante meditación inicial, y esto contamina todas las comparaciones posteriores?

Fundamento teórico:
Normalización respecto a línea base es práctica estándar en psicofisiología, pero solo funciona si la línea base es comparable entre participantes.

Análisis guía:

Caracterización de meditación inicial por grupo:
Dividir participantes por nivel de estrés autoreportado pre-experimento
Comparar: EDA, Alpha, HR durante meditación inicial entre grupos
¿Los "estresados" tienen baseline diferente?
Persistencia del efecto:
¿El nivel de estrés inicial predice respuesta en tareas posteriores?
Calcular: correlación entre estrés inicial y (a) EDA máximo durante video emocional, (b) autoreporte de demanda en matemática
Recuperación durante meditación final:
Comparar meditación inicial vs final
¿Los participantes inicialmente estresados "convergen" hacia los no estresados?
¿O las diferencias persisten?
Lo que buscan:

Evidencia de heterogeneidad basal que puede confundir interpretaciones
Necesidad potencial de normalización intra-participante
Limitaciones de "one size fits all" en análisis
Entregables específicos - Componente 2
Sección del documento (máximo 3.5 páginas):

Para cada fenómeno explorado (mínimo 3 de los 6, deben incluir obligatoriamente Fenómeno 1 y Fenómeno 2):

Pregunta específica guiando la exploración
Análisis realizado (descripción concisa del método, sin código)
Hallazgos principales con evidencia cuantitativa (no solo "observamos variabilidad")
Interpretación teórica: conexión explícita con literatura del Componente 1
Implicaciones para diseño metodológico: ¿qué sugiere esto para el enfoque final?
Visualizaciones:

Máximo 6 figuras en total para todo el Componente 2 (elijan las más informativas)
Cada figura debe tener:
Título descriptivo que comunique el hallazgo principal
Ejes etiquetados con unidades
Leyenda clara
Pie de figura que interprete qué muestra
Cada figura debe estar referenciada y discutida en el texto
Notebook reproducible:

Código limpio, comentado, ejecutable de inicio a fin sin errores
Análisis adicionales pueden estar en el notebook aunque no aparezcan en el documento
Incluir semilla aleatoria para reproducibilidad
Sección de "Callejones sin salida" documentando qué probaron que no funcionó
Criterios de evaluación - Componente 2
Parsimonia (15%): Pocas visualizaciones, alta densidad de insight. Cada figura justifica su inclusión.
Conexión teoría-datos (15%): ¿Cada análisis empírico está explícitamente vinculado a predicción teórica?
Rigor en interpretación (10%): ¿Distinguen correlación de causa? ¿Reconocen limitaciones? ¿Reportan resultados negativos relevantes?
Originalidad (5%): ¿Identificaron fenómenos no obvios que otros equipos no verían?
COMPONENTE 3: Formulación de Pregunta de Investigación (15%)
Objetivo
Cristalizar su comprensión en una pregunta específica, viable y relevante que guiará el resto del proyecto.

Qué hacer
Formular una pregunta de investigación principal que:

Sea específica y acotada (no "¿qué causa arousal?" sino "¿el desacuerdo entre algoritmos faciales predice disociación entre autoreporte y EDA?")
Esté fundamentada en literatura (llena un vacío) Y en datos (es viable con este dataset)
Tenga implicación práctica o teórica (¿por qué al campo de affective computing / learning analytics le importaría la respuesta?)
Reconozca sus límites (¿qué NO podrá afirmar incluso si responde la pregunta?)
Formato requerido
Pregunta de Investigación:
[Formulación precisa de la pregunta, una oración]

Justificación Teórica: (1 párrafo)
¿Qué vacío en la literatura llena? ¿Qué tensión resuelve o explora? Citar específicamente 2-3 fuentes del Componente 1.

Justificación Empírica: (1 párrafo)
¿Qué observaron en su exploración (Componente 2) que hace esta pregunta viable y relevante? Incluir evidencia cuantitativa específica.

Diseño Metodológico Preliminar: (1 párrafo)
¿Qué aproximación metodológica general usarían? (ej: análisis de correlación cruzada con lags, clustering de participantes por patrones multimodales, modelo de ecuaciones estructurales, análisis de series temporales por tarea, etc.)

No es necesario especificar hiperparámetros, pero sí justificar por qué ese enfoque y no otro.

Limitaciones Anticipadas: (1 párrafo)
¿Qué NO podrán afirmar? ¿Qué supuestos deben hacer? ¿Qué confusores no pueden controlar? (ej: "No podemos inferir causalidad por diseño observacional", "No tenemos ground truth de estados emocionales internos", "Tamaño muestral de 41 limita generalización", etc.)

Contribución Esperada: (1 párrafo)
Si responden esta pregunta satisfactoriamente, ¿qué nueva comprensión aportarían al campo? Sea específico: no "mejor entendimiento de emociones" sino "evidencia cuantitativa de que fusión temporal a 1 Hz en datasets multimodales puede generar falsos negativos en detección de relaciones debido a latencias..."

Ejemplos de preguntas bien vs mal formuladas
Mal: "¿Podemos predecir emociones con machine learning usando EEG?"
Por qué está mal: Es pregunta de ingeniería, no ciencia. La respuesta es "probablemente sí con accuracy X", pero no avanza comprensión teórica.

Bien: "¿La latencia de respuesta electrodermal (2-3s) relativa a expresiones faciales (~250ms) genera patrones de correlación espuria cuando las señales se agregan a intervalos de 1 segundo, y esto explica las bajas correlaciones reportadas en literatura de emotion recognition multimodal?"
Por qué está bien: Pregunta por mecanismo, tiene implicación metodológica para el campo, es comprobable con estos datos.

 

Mal: "¿Qué algoritmo facial funciona mejor?"
Por qué está mal: Benchmarking sin contribución conceptual.

Bien: "¿Los desacuerdos sistemáticos entre ResMaskNet y SVM en codificación facial identifican participantes que están activamente suprimiendo expresión emocional, como lo sugiere disociación entre baja expresividad facial y alto arousal fisiológico (EDA)?"
Por qué está bien: Propone que desacuerdo es señal informativa, conecta con teoría de suppression, tiene implicaciones para interpretación de datos faciales.

 

Mal: "¿Las emociones afectan el aprendizaje?"
Por qué está mal: Demasiado amplia, requiere décadas de investigación, no especifica mecanismos.

Bien: "¿El nivel de congruencia entre valencia autoreportada y expresión facial durante tareas de evaluación predice el grado de disociación entre demanda cognitiva percibida (autoreporte) y carga cognitiva inferida (patrones de Alpha/HR), sugiriendo que supresión emocional consume recursos cognitivos?"
Por qué es bien: Específica, mecanística, comprobable con variables disponibles, conecta literatura de emotion regulation con cognitive load.

Criterios de evaluación - Componente 3
Especificidad y viabilidad (5%): ¿La pregunta es respondible en 8 semanas con 41 participantes y estas modalidades?
Fundamentación sólida (5%): ¿Conecta orgánicamente con teoría Y con fenómenos observados?
Originalidad (3%): ¿Es no trivial? ¿No está ya completamente respondida en literatura?
Honestidad sobre limitaciones (2%): ¿Reconocen qué no podrán concluir?
ESTRUCTURA DEL ENTREGABLE FINAL
Documento (máximo 8 páginas, sin contar referencias)
Introducción (0.5 páginas)
Contexto del problema (affective computing en learning analytics)
Motivación del dataset NPFC-Test
Estructura del documento
Revisión de Literatura y Posicionamiento (3 páginas)
Componente 1 completo
Exploración Estratégica (3.5 páginas)
Componente 2 completo
Pregunta de Investigación (1 página)
Componente 3 completo
Referencias (no cuenta en límite de páginas)
Formato APA
Mínimo 10 fuentes académicas
Verificar que cada referencia existe y es accesible
Notebook Reproducible
Requisitos técnicos:

Ejecutable de inicio a fin sin errores
Código documentado con propósito de cada sección
Incluir requirements.txt o environment.yml con dependencias
Estructura sugerida:
  notebooks/
    01_data_loading_and_inspection.ipynb
    02_phenomenon_1_temporal_asynchrony.ipynb
    03_phenomenon_2_algorithm_disagreement.ipynb
    ...
  utils/
    data_loader.py
    preprocessing.py
    visualization.py
  outputs/
    figures/  # todas las figuras del documento
  README.md  # instrucciones para reproducir
Contenido esperado:

Análisis puede ser más extenso que lo reportado en documento
Sección de "Experimentos que no funcionaron" documentando callejones sin salida
Comentarios explicando decisiones de preprocesamiento
Lo Que Distingue una Entrega Sobresaliente
Una entrega competente hace lo pedido correctamente.
Una entrega sobresaliente demuestra:

Madurez científica
Reconocen que no saber algo es información valiosa ("esperábamos correlación entre X e Y por teoría Z, pero r=0.03; posibles explicaciones: ...")
Identifican trade-offs metodológicos sin que se los pidan ("agregación temporal mejora SNR pero pierde dinámica transitoria")
Conectan hallazgos empíricos con teoría de manera no obvia (no solo "esto confirma X" sino "esto cuestiona el supuesto Y en X")
Pensamiento crítico
Cuestionan supuestos implícitos en la literatura ("aunque papers asumen que EDA mide arousal puro, nuestros datos sugieren confusión con carga cognitiva")
Identifican limitaciones del dataset que otros pasarían por alto ("el 73% de participantes usó lentes, posible interferencia con eye-tracking de Kinect")
Proponen pregunta original, no derivativa
Rigor en la incertidumbre
Distinguen claramente "observamos X" de "concluimos Y"
Reportan resultados negativos relevantes ("esperábamos que Alpha disminuyera durante concentración, pero 6/41 participantes mostraron patrón opuesto")
Reconocen confusores plausibles explícitamente ("no podemos separar efecto de contenido emocional vs familiaridad con tipo de tarea")
Parsimonia
Cada figura aporta insight no redundante
Cada párrafo avanza el argumento
Claridad sin sacrificar precisión
Preguntas Frecuentes Anticipadas
P: ¿Podemos cambiar la pregunta de investigación después de esta entrega?
R: Pueden refinarla, especificarla mejor, o ajustar alcance basándose en feedback. No pueden cambiarla radicalmente sin justificación fundada (ej: descubrieron limitación crítica del dataset que imposibilita responderla). Cambios mayores requieren aprobación del instructor.

P: ¿Cuántos fenómenos debemos explorar?
R: Mínimo 3, incluyendo obligatoriamente Fenómeno 1 (asincronía temporal) y Fenómeno 2 (desacuerdos algorítmicos). Calidad sobre cantidad: tres fenómenos bien documentados con análisis profundo valen más que seis descritos superficialmente.

P: ¿Debemos incluir todos los análisis exploratorios que hicimos?
R: No. El documento reporta lo relevante para justificar su pregunta. Los callejones sin salida instructivos sí se documentan (en documento o notebook). Los intentos sin aprendizaje van en sección "Experimentos descartados" del notebook.

P: Si encontramos que las señales no correlacionan como esperábamos, ¿es un hallazgo negativo válido?
R: Absolutamente. Resultados negativos informativos son contribuciones científicas valiosas. "Control-Value Theory predice X, pero observamos Y; posibles explicaciones incluyen..." es ciencia rigurosa.

P: ¿Podemos usar datos de solo algunos participantes si encontramos que otros tienen problemas de calidad?
R: Sí, pero deben documentar criterios de exclusión y reportar cuántos fueron excluidos y por qué. Exclusiones post-hoc para "mejorar resultados" no son aceptables.

P: ¿Qué nivel de sofisticación estadística se espera en esta entrega?
R: Correlaciones, comparaciones de medias, visualizaciones de series temporales, estadísticos descriptivos focalizados. NO se espera modelos complejos todavía. Eso es para entregas posteriores. Esta entrega es sobre formular la pregunta correcta, no sobre métodos sofisticados.

 

Nota Final: La Diferencia Entre Parecer Científico y Ser Científico

Pueden producir un documento con todas las secciones requeridas, citar 12 artículos, generar 6 figuras, completar la tabla de marcos teóricos, y aún así no haber hecho ciencia.

La ciencia no es un checklist de componentes formales.

Lo que distingue investigación científica genuina:

Curiosidad real, no simulada
Honestidad intelectual al reconocer qué no saben
Rigor en la evidencia, no solo en la presentación
Preguntas que surgen de observación cuidadosa, no de lo que creen que queremos escuchar
 

Referencias:

Azevedo, R., & Gašević, D. (2019). Analyzing multimodal multichannel data about self-regulated learning with advanced learning technologies: Issues and challenges. Computers in Human Behavior, 96, 207-210. https://doi.org/10.1016/j.chb.2019.03.025Enlaces a un sitio externo.

Barrett, L. F. (2017). How emotions are made: The secret life of the brain. Houghton Mifflin Harcourt.

Blikstein, P., & Worsley, M. (2016). Multimodal learning analytics and education data mining: Using computational technologies to measure complex learning tasks. Journal of Learning Analytics, 3(2), 220-238. https://doi.org/10.18608/jla.2016.32.11Enlaces a un sitio externo.

Boucsein, W. (2012). Electrodermal activity (2nd ed.). Springer Science & Business Media. https://doi.org/10.1007/978-1-4614-1126-0Enlaces a un sitio externo.

Calvo, R. A., & D'Mello, S. (2010). Affect detection: An interdisciplinary review of models, methods, and their applications. IEEE Transactions on Affective Computing, 1(1), 18-37. https://doi.org/10.1109/T-AFFC.2010.1Enlaces a un sitio externo.

Dawson, M. E., Schell, A. M., & Filion, D. L. (2007). The electrodermal system. En J. T. Cacioppo, L. G. Tassinary, & G. G. Berntson (Eds.), Handbook of psychophysiology (3rd ed., pp. 159-181). Cambridge University Press.

Ekman, P. (1972). Universals and cultural differences in facial expressions of emotion. En J. Cole (Ed.), Nebraska Symposium on Motivation (Vol. 19, pp. 207-283). University of Nebraska Press.

Giannakos, M. N., Sharma, K., Pappas, I. O., Kostakos, V., & Velloso, E. (2020). Multimodal data as a means to understand the learning experience. International Journal of Information Management, 48, 108-119. https://doi.org/10.1016/j.ijinfomgt.2019.02.003Enlaces a un sitio externo.