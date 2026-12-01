# wt_inventory · entrega

Base verificada en GitHub y en el ref local `origin/main` **`bf1224d3284f37f6bf133626d6cba8b245192d88`**. Corte **2026-12-01T01:05:16+01:00**.

El inventario reúne 625 checkouts y exportaciones, 259 bundles Git, 150 almacenes auxiliares, 0 rutas registradas ausentes y 241 directorios de build. Hay 128 rutas DELETE-OK, 50 KEEP-UNTIL-MERGE y 706 KEEP entre los checkouts/exportaciones y bundles.

La lista posmerge puede comprobar y retirar 124 worktrees y 4 bundles, con 3.86 GiB medidos en 52 rutas. Se conservaron todos los archivos y registros. [Inventario y comandos](wt-inventory-1130.md)

## Entrega y comprobación

- Commit privado de documentación en `D:/tmp/wt-inventory-wt` con HEAD separado. El bundle incremental `D:/tmp/wt_inventory.bundle` se verifica con `git bundle verify` desde un repositorio que contiene la base. El SHA de entrega queda en el registro. [Coordinación](../../ds41-coord.md)
- WSL. El fetch directo encontró los metadatos Git montados en solo lectura y el fetch aislado no resolvió GitHub. El conector confirmó el SHA remoto. Se importó el ref local verificado al repositorio de trabajo aislado.
- La revisión identifica 1 tamaños sin lectura, 391 calculados desde el índice Git, 7 parciales y 2 archivos enumerados sin lectura en el barrido de referencias. Las rutas con comprobaciones Git incompletas quedan protegidas.
- El estado local de 119 worktrees candidatos se comprobará en la vista previa posmerge.
- Ticket para `tk_runner2` **NONE** (inventario de disco y documentación privada). Validación en WSL con Git, tamaños, sintaxis Bash y comprobaciones de coherencia del inventario.
