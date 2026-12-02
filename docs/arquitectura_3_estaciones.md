# Arquitectura para 3 estaciones

## Principio
Cada estación de inspección tiene **su propio contenedor de inferencia**, con el mismo contrato de API y su propio modelo. Los registros de todas las estaciones se envían a un almacenamiento central.

```
Estación 1 (PC12 Inyectado)  → contenedor api  ─┐
Estación 2 (por definir)      → contenedor api  ─┼→ almacenamiento central de logs
Estación 3 (por definir)      → contenedor api  ─┘        │
                                                          └→ panel / UI IMAVISION
```

## Qué es igual en las tres estaciones
- La misma imagen de Docker y el mismo contrato: `GET /health`, `GET /info`, `POST /predict`.
- La misma forma de autenticación (HTTP Basic) y el mismo formato de respuesta.
- El mismo `Dockerfile`, `docker-compose.yml` y `scripts/smoke_test.ps1`.

## Qué cambia en cada estación
- La variable `STATION` (por ejemplo `PC12`), que aparece en `/info` y en cada línea del log.
- El modelo y su umbral de decisión, porque cada estación tiene defectos distintos.
- La cámara y la iluminación (en el caso de PC12: Basler ace 2, vistas V1, V2 y V3).
- Las credenciales, una por estación.

## Por qué un contenedor por estación
- **Aislamiento:** si falla una estación, las otras siguen funcionando.
- **Latencia:** la inferencia ocurre en la planta, cerca de la cámara (edge), sin depender de la red para decidir.
- **Actualización independiente:** cada estación hace su propio blue/green.
- **Escalado simple:** agregar una estación es copiar la configuración y cambiar `STATION`, el modelo y las credenciales.

## Datos centralizados
- Cada predicción se registra con `station`, hora, veredicto, confianza, versión del modelo y tiempo de inferencia.
- Los registros se suben de forma asíncrona (cola local) a un almacenamiento central, de modo que un corte de red no detiene la inspección.
- La UI IMAVISION filtra por estación y muestra el estado de las tres.

## Riesgos y límites
- Si una estación pierde conexión, trabaja con su cola local y sincroniza al reconectarse.
- El modelo de cada estación debe versionarse por separado (model card propia).
- Las estaciones 2 y 3 se definen con el plan de planta; aquí se describe la arquitectura, no su modelo.