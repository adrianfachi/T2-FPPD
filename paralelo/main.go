package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"time"

	mpi "github.com/mvneves/gompi"
)

const semente = 42

func main() {
	n := flag.Int("n", 5000, "dimensão das matrizes")
	flag.Parse()
	N := *n

	mpi.Init()
	defer mpi.Finalize()

	world := mpi.NewComm(true)
	rank := world.GetRank()
	size := world.GetSize()
	host, _ := os.Hostname()
	inicio := time.Now()

	base, resto := N/size, N%size
	linhas := base
	if rank < resto {
		linhas++
	}
	inicioLinhas := rank*base + min(rank, resto)

	var A, B []float64
	var tGeracao, tDistribuicao, tCalculo, tColeta time.Duration

	if rank == 0 {
		fmt.Printf("Paralelo: N=%d, processos=%d, host=%s\n", N, size, host)
		A, B = geraMatrizes(N)
		tGeracao = time.Since(inicio)

		distribInicio := time.Now()
		for dest := 1; dest < size; dest++ {
			db, dr := N/size, N%size
			dlinhas := db
			if dest < dr {
				dlinhas++
			}
			dinicio := dest*db + min(dest, dr)
			world.Send(B, dest, 1)
			world.Send(A[dinicio*N:(dinicio+dlinhas)*N], dest, 2)
		}
		tDistribuicao = time.Since(distribInicio)

		Alocal := A[inicioLinhas*N : (inicioLinhas+linhas)*N]
		Clocal := make([]float64, linhas*N)
		calcInicio := time.Now()
		multiplica(Alocal, B, Clocal, N)
		tCalculo = time.Since(calcInicio)

		C := make([]float64, N*N)
		copy(C[inicioLinhas*N:(inicioLinhas+linhas)*N], Clocal)
		coletaInicio := time.Now()
		temposCalculo := make([]float64, size)
		temposCalculo[0] = tCalculo.Seconds()
		temposDistribuicao := make([]float64, size)
		temposDistribuicao[0] = tDistribuicao.Seconds()
		for src := 1; src < size; src++ {
			sbase, sresto := N/size, N%size
			slinhas := sbase
			if src < sresto {
				slinhas++
			}
			sinicio := src*sbase + min(src, sresto)
			buf := make([]float64, slinhas*N)
			world.Recv(&buf, src, 3)
			copy(C[sinicio*N:(sinicio+slinhas)*N], buf)
			tbuf := make([]float64, 1)
			world.Recv(&tbuf, src, 4)
			temposCalculo[src] = tbuf[0]
			tdbuf := make([]float64, 1)
			world.Recv(&tdbuf, src, 5)
			temposDistribuicao[src] = tdbuf[0]
		}
		tColeta = time.Since(coletaInicio)

		tTotal := time.Since(inicio)
		fmt.Printf("Tempo de geração:       %.3f s\n", tGeracao.Seconds())
		fmt.Printf("Tempo de distribuição:  %.3f s\n", tDistribuicao.Seconds())
		fmt.Printf("Tempo de cálculo:       %.3f s\n", tCalculo.Seconds())
		fmt.Printf("Tempo de coleta:        %.3f s\n", tColeta.Seconds())
		fmt.Printf("Tempo total:            %.3f s\n", tTotal.Seconds())
		for rankCalculo, tempo := range temposCalculo {
			fmt.Printf("Tempo de cálculo rank %d: %.3f s\n", rankCalculo, tempo)
		}
		rankMaisLento, tempoMaisLento := 0, temposCalculo[0]
		for rankCalculo, tempo := range temposCalculo {
			if tempo > tempoMaisLento {
				rankMaisLento, tempoMaisLento = rankCalculo, tempo
			}
		}
		fmt.Printf("Rank mais lento no cálculo: %d (%.3f s)\n", rankMaisLento, tempoMaisLento)
		for rankDistribuicao, tempo := range temposDistribuicao {
			fmt.Printf("Tempo de distribuição rank %d: %.3f s\n", rankDistribuicao, tempo)
		}
		verifica(C, N)
	} else {
		distInicio := time.Now()
		B = make([]float64, N*N)
		world.Recv(&B, 0, 1)
		A = make([]float64, linhas*N)
		world.Recv(&A, 0, 2)
		tDistribuicao = time.Since(distInicio)

		C := make([]float64, linhas*N)
		calcInicio := time.Now()
		multiplica(A, B, C, N)
		tCalculo = time.Since(calcInicio)

		world.Send(C, 0, 3)
		world.Send([]float64{tCalculo.Seconds()}, 0, 4)
		world.Send([]float64{tDistribuicao.Seconds()}, 0, 5)
		fmt.Printf("Rank %d: host=%s, Tempo de distribuição=%.3f s, Tempo de cálculo=%.3f s\n",
			rank, host, tDistribuicao.Seconds(), tCalculo.Seconds())
	}
}

// geraMatrizes devolve as matrizes A e B, de dimensão n×n, guardadas em
// slices unidimensionais linha a linha: o elemento [i][j] fica na posição i*n + j.
func geraMatrizes(n int) (A, B []float64) {
	rng := rand.New(rand.NewSource(semente))
	A = make([]float64, n*n)
	B = make([]float64, n*n)
	for i := range A {
		A[i] = rng.Float64()
	}
	for i := range B {
		B[i] = rng.Float64()
	}
	return A, B
}

// multiplica calcula C = A × B para um bloco de linhas de A.
// A e C têm o mesmo número de linhas (len(A)/n); B é a matriz n×n inteira.
//
// Os laços estão na ordem i-k-j: o laço interno percorre uma linha de B e
// uma linha de C, posições contíguas na memória, o que aproveita a cache.
func multiplica(A, B, C []float64, n int) {
	linhas := len(A) / n
	for i := 0; i < linhas; i++ {
		ci := C[i*n : (i+1)*n]
		for j := range ci {
			ci[j] = 0
		}
		for k := 0; k < n; k++ {
			a := A[i*n+k]
			bk := B[k*n : (k+1)*n]
			for j := range ci {
				ci[j] += a * bk[j]
			}
		}
	}
}

// verifica imprime os quatro cantos de C e a soma de todos os elementos.
// A saída deve ser idêntica nas versões sequencial e paralela.
func verifica(C []float64, n int) {
	fmt.Println("Verificação:")
	fmt.Printf("  C[0][0]     = %.15f\n", C[0])
	fmt.Printf("  C[0][N-1]   = %.15f\n", C[n-1])
	fmt.Printf("  C[N-1][0]   = %.15f\n", C[(n-1)*n])
	fmt.Printf("  C[N-1][N-1] = %.15f\n", C[(n-1)*n+n-1])
	soma := 0.0
	for _, v := range C {
		soma += v
	}
	fmt.Printf("  Checksum    = %.15f\n", soma)
}
