# myapp/urls.py

from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import FactAnomaliesViewSet, FactCorrelationMatrixViewSet, FactPositionvsCurrentViewSet, FactPositionvsSpeedViewSet, ModelResultsViewSet, MotorDimensionViewSet, ParametersThresholdViewSet, TimeDimensionViewSet, OriginalMotorDataViewSet

router = DefaultRouter()
router.register(r'fact_anomalies', FactAnomaliesViewSet)
router.register(r'fact_correlationmatrix', FactCorrelationMatrixViewSet)
router.register(r'fact_positionvscurrent', FactPositionvsCurrentViewSet)
router.register(r'fact_positionvsspeed', FactPositionvsSpeedViewSet)
router.register(r'model_results', ModelResultsViewSet)
router.register(r'motor_dimension', MotorDimensionViewSet)
router.register(r'parameters_threshold', ParametersThresholdViewSet)
router.register(r'time_dimension', TimeDimensionViewSet)
router.register(r'original_motor_data', OriginalMotorDataViewSet)

urlpatterns = [
    path('', include(router.urls)),
    
]
