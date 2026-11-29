# T2: versões sequencial e paralela

Compilar e executar no cluster, com o ambiente configurado como na aula 19:

```bash
go build -o sequencial .
./sequencial            # N = 5000
./sequencial -n 500     # matrizes menores, só para testes
```

Estrutura da entrega:

```text
sequencial/  versão sequencial fornecida
paralelo/    versão MPI
```

Cada pasta possui seu próprio `go.mod`. Para compilar no cluster:

```bash
source /caminho/setup.sh
cd sequencial && go build -o sequencial .
cd ../paralelo && go build -o paralelo .
```

No cluster, execute a versão paralela com:

```bash
mpirun -np 8 ./paralelo/paralelo
```

As medições do trabalho usam N = 5000 e são feitas por job batch. O script `sequencial.job` mede a versão sequencial (10 repetições, nó exclusivo) e serve de modelo para os scripts da versão paralela:

```bash
sbatch sequencial.job
```
