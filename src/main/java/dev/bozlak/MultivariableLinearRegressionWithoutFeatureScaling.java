package dev.bozlak;

public class MultivariableLinearRegressionWithoutFeatureScaling
{
    static int n = 2;
    static double[] coefficientsArray = {149.1959, 4.08469};
    static double constantCoefficient = 1.37315;

    public static void main( String[] args )
    {
        double[][] m2AndRoomCountInputsDataSet = getGeminiCreatedInputsDataSet();
        double[] rentalPriceOutputs = getGeminiCreatedOutputs();

        double learningRateAlpha = 0.00003;
        int loopCountForTrain = 1_000_000;

        trainDataSet(m2AndRoomCountInputsDataSet, rentalPriceOutputs, loopCountForTrain, learningRateAlpha);

        // **** Learning Too Slow !! *****
    }

    static double f(double[] xVector){
        if (n != xVector.length){
            throw new RuntimeException("Coefficient array length and Data Set one sample array size must be equal!!");
        }

        double result = 0;
        for (int i = 0; i < n; i++){
            result += coefficientsArray[i] * xVector[i];
        }
        return result + constantCoefficient;
    }

    static double J(double[][] realInputs, double[] realOutputs){
        int m = validateDataSet(realInputs, realOutputs);

        double j = 0;
        for (int i = 0; i < m; i++){
            j += Math.pow(f(realInputs[i]) - realOutputs[i], 2);
        }

        return j / m;
    }

    static double dJ_daj(double[][] realInputs, double[] realOutputs, int j){
        int m = validateDataSet(realInputs, realOutputs);

        if (j < 0 || j > n){
            throw new RuntimeException("Invalid j index : j must be in [0," + n + "] whole number!!");
        }

        double result = 0;
        for (int i = 0; i < m; i++){
            result += realInputs[i][j] * (f(realInputs[i]) - realOutputs[i]);
        }

        return (2 * result) / m;
    }

    static double dJ_db(double[][] realInputs, double[] realOutputs){
        int m = validateDataSet(realInputs, realOutputs);

        double result = 0;
        for (int i = 0; i < m; i++){
            result += (f(realInputs[i]) - realOutputs[i]);
        }

        return (2 * result) / m;
    }

    static void trainDataSet(double[][] realInputs, double[] realOutputs, int loopCountForTrain, double alpha){
        validateDataSet(realInputs, realOutputs);

        System.out.println("Before train, aArray = " + toStringAArray() + ", b = " + constantCoefficient +
                ", J = " + J(realInputs, realOutputs));

        double[] tempCoefficientArray = new double[n];
        double tempB = 0;
        for (int i = 0; i < loopCountForTrain; i++){
            for (int j = 0; j < n; j++){
                tempCoefficientArray[j] = coefficientsArray[j] - alpha * dJ_daj(realInputs, realOutputs, j);
            }

            tempB = constantCoefficient - alpha * dJ_db(realInputs, realOutputs);

            System.arraycopy(tempCoefficientArray, 0, coefficientsArray, 0, n);
            constantCoefficient = tempB;

            System.out.println((i+1) + ". loop : aArray = " + toStringAArray() + ", b = " + constantCoefficient +
                    ", J = " + J(realInputs, realOutputs));
        }
    }

    static String toStringAArray(){
        String stringAArray = "[";
        for (int i = 0; i < n; i++)
            stringAArray += (coefficientsArray[i] + ", ");
        stringAArray = stringAArray.substring(0, stringAArray.length()-2) + "]";
        return stringAArray;
    }

    static int validateDataSet(double[][] realInputs, double[] realOutputs){
        if (realInputs[0].length != n){
            throw new RuntimeException("Real Inputs Array one sample array not correct size (!= n) !!");
        }

        int m = realInputs.length;
        if (m != realOutputs.length){
            throw new RuntimeException("Real Inputs array and Real Outputs array must be same size!!");
        }

        return m;
    }

    static double[][] getGeminiCreatedInputsDataSet(){
        return new double[][] {
                {55.0, 1.0}, {130.0, 4.0}, {85.0, 2.0}, {45.0, 1.0}, {110.0, 3.0},
                {60.0, 2.0}, {145.0, 4.0}, {95.0, 3.0}, {70.0, 2.0}, {170.0, 5.0},
                {50.0, 1.0}, {125.0, 3.0}, {80.0, 2.0}, {40.0, 1.0}, {105.0, 3.0},
                {65.0, 2.0}, {135.0, 4.0}, {90.0, 3.0}, {75.0, 2.0}, {150.0, 4.0},
                {58.0, 1.0}, {115.0, 3.0}, {88.0, 2.0}, {48.0, 1.0}, {108.0, 3.0},
                {62.0, 2.0}, {140.0, 4.0}, {92.0, 3.0}, {72.0, 2.0}, {165.0, 5.0},
                {52.0, 1.0}, {128.0, 3.0}, {82.0, 2.0}, {42.0, 1.0}, {102.0, 3.0},
                {68.0, 2.0}, {138.0, 4.0}, {98.0, 3.0}, {78.0, 2.0}, {155.0, 4.0},
                {54.0, 1.0}, {122.0, 3.0}, {84.0, 2.0}, {46.0, 1.0}, {112.0, 3.0},
                {64.0, 2.0}, {142.0, 4.0}, {94.0, 3.0}, {74.0, 2.0}, {180.0, 5.0},
                {56.0, 1.0}, {132.0, 4.0}, {86.0, 2.0}, {44.0, 1.0}, {114.0, 3.0},
                {66.0, 2.0}, {148.0, 4.0}, {96.0, 3.0}, {76.0, 2.0}, {168.0, 5.0},
                {51.0, 1.0}, {124.0, 3.0}, {81.0, 2.0}, {41.0, 1.0}, {104.0, 3.0},
                {61.0, 2.0}, {134.0, 4.0}, {91.0, 3.0}, {71.0, 2.0}, {152.0, 4.0},
                {59.0, 1.0}, {118.0, 3.0}, {89.0, 2.0}, {49.0, 1.0}, {109.0, 3.0},
                {63.0, 2.0}, {144.0, 4.0}, {93.0, 3.0}, {73.0, 2.0}, {162.0, 5.0},
                {53.0, 1.0}, {126.0, 3.0}, {83.0, 2.0}, {43.0, 1.0}, {103.0, 3.0},
                {67.0, 2.0}, {136.0, 4.0}, {97.0, 3.0}, {77.0, 2.0}, {158.0, 4.0},
                {57.0, 1.0}, {120.0, 3.0}, {87.0, 2.0}, {47.0, 1.0}, {116.0, 3.0},
                {69.0, 2.0}, {146.0, 4.0}, {99.0, 3.0}, {79.0, 2.0}, {185.0, 5.0}
        };
    }

    static double[] getGeminiCreatedOutputs(){
        return new double[] {
                23000.0, 48500.0, 32000.0, 19500.0, 42000.0,
                24500.0, 54000.0, 36000.0, 28500.0, 68000.0,
                21000.0, 46500.0, 31000.0, 18000.0, 40000.0,
                26000.0, 51000.0, 34500.0, 30000.0, 58000.0,
                23500.0, 43500.0, 33500.0, 20500.0, 41000.0,
                25000.0, 52500.0, 35000.0, 29000.0, 65000.0,
                22000.0, 47500.0, 31500.0, 18500.0, 39000.0,
                27500.0, 52000.0, 38000.0, 30500.0, 60000.0,
                22500.0, 45500.0, 32500.0, 20000.0, 42500.0,
                25500.0, 53000.0, 35500.0, 29500.0, 72000.0,
                23000.0, 49000.0, 33000.0, 19000.0, 43000.0,
                26500.0, 56000.0, 37000.0, 30000.0, 67000.0,
                21500.0, 46000.0, 31000.0, 18500.0, 39500.0,
                24500.0, 50000.0, 34500.0, 28500.0, 59000.0,
                24000.0, 44500.0, 34000.0, 21000.0, 41500.0,
                25500.0, 53500.0, 35000.0, 29500.0, 63000.0,
                22500.0, 47000.0, 32000.0, 19000.0, 39000.0,
                27000.0, 51500.0, 37500.0, 30500.0, 61000.0,
                23500.0, 45000.0, 33000.0, 20500.0, 44000.0,
                28000.0, 55000.0, 38500.0, 31000.0, 75000.0
        };
    }

}
