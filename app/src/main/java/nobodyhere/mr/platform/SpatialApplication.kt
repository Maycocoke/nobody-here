package nobodyhere.mr.platform

import android.app.Application
import com.pico.spatial.ui.foundation.dsl.launch
import nobodyhere.mr.mainApp

class SpatialApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        launch(::mainApp)
    }
}
