#include <stdio.h>
#include <Accelerate/Accelerate.h>

#include "accelbridge.h"

double vectorvector_product(double * a, double * b, int dim){
    // This function returns in res the elementwiseproduct between a and b,
    // a and b must have the same dimension dim.
    return cblas_ddot(dim,a,1,b,1);
}

void helloworld(void) {
    printf("Hello World!\n");
}

int main(){
        double a[4] = {1.0,2.0,3.0,4.0};
        double b[4] = {1.0,2.0,3.0,4.0};
        double res = vectorvector_product(a,b,4);
        printf("Res: %f",res);
}
