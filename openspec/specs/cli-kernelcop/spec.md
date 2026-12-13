# cli-kernelcop Specification

## Purpose

Exponer KernelCop como una línea de comando: juzgar un candidato con el test clásico, el ECT y el árbitro, y buscar la
configuración de precisión más rápida que pasa los dos chequeos, en el dominio cardíaco o Monte Carlo.

## Requirements

### Requirement: Comandos
El CLI SHALL ofrecer `check <candidato>` y `search`, con `--dominio cardiaco|mc` (cardíaco por defecto), `--a`
(0.10 por defecto), `--ruido` (1e-3), `--corridas` (5) y, en `check`, `--velocidad`.

#### Scenario: Ayuda
- **WHEN** se pide la ayuda del CLI
- **THEN** sale con código 0 y lista los comandos check y search

### Requirement: Candidatos
El CLI SHALL aceptar en el dominio cardíaco `fp32`, `torch`, `u-fp16`, `v-fp16`, `todo-fp16`, `dt2`, `bug:eps0` o un
nombre de configuración, y en Monte Carlo `fp32`, `camino-fp16`, `acumulador-fp16`, `todo-fp16` y `bug:ito`; MUST
terminar con un error si el candidato o el bug no existen.

#### Scenario: Alias cardíacos
- **WHEN** se pide `todo-fp16`, `bug:eps0`, `torch` o `u32-v16-c32-dt2`
- **THEN** se usan u16-v16-c16-dt1, el bug ε0, el backend PyTorch y dt×2, respectivamente

#### Scenario: Candidato inválido
- **WHEN** se pide `fp8` en el cardíaco o `bug:otro` en Monte Carlo
- **THEN** el CLI termina con un error

### Requirement: Veredicto y código de salida
`check` SHALL mostrar el test clásico, cada invariante con su banda y el valor de cada corrida, el veredicto de
KernelCop, el del árbitro (avisando si no coinciden) y MUST salir con 0 solo si pasan KernelCop y el árbitro.

#### Scenario: Bug de Itô en Monte Carlo
- **WHEN** se corre `check bug:ito --dominio mc`
- **THEN** el test clásico pasa, fallan KernelCop y el árbitro, y el código de salida es 1

#### Scenario: fp32 en Monte Carlo
- **WHEN** se corre `check fp32 --dominio mc`
- **THEN** pasan KernelCop y el árbitro, y el código de salida es 0

### Requirement: Referencia cacheada
La referencia cardíaca (30 corridas fp32 y 30 fp64) SHALL cachearse en `results/cache/`; si existen las corridas
guardadas de la sección 6 se arma desde ellas, y si no se corre una vez.

#### Scenario: Segunda consulta
- **WHEN** se corre `check` cardíaco por segunda vez con el mismo régimen y ruido
- **THEN** la referencia se lee del caché sin volver a simular

### Requirement: Salida sin colores
La salida MUST omitir los códigos ANSI cuando no es una terminal o cuando `NO_COLOR` está definido, y las tablas SHALL
alinear columnas ignorando esos códigos.

#### Scenario: Tabla
- **WHEN** se imprime una tabla de 2 filas con marcas de pasa/falla
- **THEN** salen 3 líneas (encabezado y filas)
