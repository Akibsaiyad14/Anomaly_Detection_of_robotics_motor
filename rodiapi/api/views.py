from django.shortcuts import render

# Create your views here.

# myapp/views.py

from rest_framework import viewsets
from .models import FactAnomalies, FactCorrelationMatrix, FactPositionvsCurrent, FactPositionvsSpeed, ModelResults, MotorDimension, ParametersThreshold, TimeDimension, OriginalMotorData
from .serializers import FactAnomaliesSerializer, FactCorrelationMatrixSerializer, FactPositionvsCurrentSerializer, FactPositionvsSpeedSerializer, ModelResultsSerializer, MotorDimensionSerializer, ParametersThresholdSerializer, TimeDimensionSerializer, OriginalMotorDataSerializer

from .pagination import CustomPageNumberPagination



class FactAnomaliesViewSet(viewsets.ModelViewSet):
    queryset = FactAnomalies.objects.all()
    serializer_class = FactAnomaliesSerializer

    pagination_class = CustomPageNumberPagination


    def get_queryset(self):
        motor = self.request.query_params.get('motor', None)
        print('motorfact  ', motor)
        if motor:
            return self.queryset.filter(motor=motor)
        return self.queryset

class FactCorrelationMatrixViewSet(viewsets.ModelViewSet):
    queryset = FactCorrelationMatrix.objects.all()
    serializer_class = FactCorrelationMatrixSerializer

    pagination_class = CustomPageNumberPagination


    def get_queryset(self):
        motor = self.request.query_params.get('motor', None)
        print('motor  ', motor)
        if motor:
            return self.queryset.filter(motor=motor)
        return self.queryset

class FactPositionvsCurrentViewSet(viewsets.ModelViewSet):
    queryset = FactPositionvsCurrent.objects.all()
    serializer_class = FactPositionvsCurrentSerializer

    pagination_class = CustomPageNumberPagination


class FactPositionvsSpeedViewSet(viewsets.ModelViewSet):
    queryset = FactPositionvsSpeed.objects.all()
    serializer_class = FactPositionvsSpeedSerializer

    pagination_class = CustomPageNumberPagination

    print(serializer_class)

class ModelResultsViewSet(viewsets.ModelViewSet):
    queryset = ModelResults.objects.all()
    serializer_class = ModelResultsSerializer

    pagination_class = CustomPageNumberPagination


class MotorDimensionViewSet(viewsets.ModelViewSet):
    queryset = MotorDimension.objects.all()
    serializer_class = MotorDimensionSerializer

class ParametersThresholdViewSet(viewsets.ModelViewSet):
    queryset = ParametersThreshold.objects.all()
    serializer_class = ParametersThresholdSerializer

    pagination_class = CustomPageNumberPagination


class TimeDimensionViewSet(viewsets.ModelViewSet):
    queryset = TimeDimension.objects.all()
    serializer_class = TimeDimensionSerializer

    pagination_class = CustomPageNumberPagination



class OriginalMotorDataViewSet(viewsets.ModelViewSet):
    queryset = OriginalMotorData.objects.all()
    serializer_class = OriginalMotorDataSerializer

    pagination_class = CustomPageNumberPagination

    def get_queryset(self):
        queryset = super().get_queryset()
        motor = self.request.query_params.get('motor', None)
        print('originalmoto',  motor)
        if motor:
            queryset = queryset.filter(motor_id=motor)
        return queryset
