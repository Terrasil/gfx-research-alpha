        figures::Installation gallery_;
        bool saveClean_=false;
        void figurePose(bool detail=false){
            const bool blossom=transparentGeometry_==figures::iris;
            camera_.set_target({1.32f,blossom?1.24f:1.12f,0});
            camera_.set_pitch(detail?.12f:.084f);
            camera_.set_yaw(detail?1.14f:blossom?1.54f:1.76f);
            camera_.set_distance(detail?2.54f:3.78f);
            camera_.set_fov(detail?45.f:49.f);
        }
        void selectFigure(int geometry){
            transparentGeometry_=geometry;
            showSponza_=sponzaLoaded_;
            method_=METHOD_PATTERN_BINNED;
            lightCount_=64;
            kernel_=4;
            aoMode_=alphaMode_=phase_=historyFrames_=ablation_=0;
            aoDebug_=false;
            alpha_=geometry==figures::iris?.42f:.32f;
            transparentMotionOffset_={0,0,0};
            figurePose();
        }
        void exportFigures(){
            namespace fs=std::filesystem;
            if(!sponzaLoaded_)throw std::runtime_error("Gallery export requires Sponza from the pinned base project");
            const auto dir=launchOptions_.galleryRoot/("glass-"+std::to_string(std::chrono::system_clock::now().time_since_epoch().count()));
            fs::create_directories(dir);
            std::ofstream log(dir/"frames.csv");
            log<<"scene,method,width,height,opacity,lights,kernel,covered,max_fragments,pixels_9plus_ids,count_mismatches,overflow,reference_valid,eye_x,eye_y,eye_z,fov_deg\n";
            gfx::research::Framebuffer photo;
            const gfx::research::ColorAttachmentDesc rgb[]={{GL_RGBA8,GL_NEAREST,GL_NEAREST}};
            if(!photo.create(renderWidth_,renderHeight_,rgb,false))throw std::runtime_error("Gallery capture allocation failed");
            const std::size_t n=std::size_t(renderWidth_)*renderHeight_;
            std::ofstream quality(dir/"comparison.csv");
            quality<<"scene,method,covered,peak,valid,rmse_linear_rgb\n";
            for(int geo:{figures::iris,figures::mountains}){
                selectFigure(geo);
                const std::string name=TRANSPARENT_GEOMETRY_IDS[geo];
                const auto vp=camera_.view_projection(float(renderWidth_)/renderHeight_);
                const auto eye=camera_.position();
                renderOpaque(vp);
                renderDepthPeeledReference(vp,true);
                const auto counts=readSceneOverdraw(vp);
                const auto peeled=readTextureRgba(depthPeelAccum_.color(1),renderWidth_,renderHeight_);
                unsigned peak=0;
                std::size_t covered=0,mismatch=0,deep=0;
                for(std::size_t i=0;i<n;++i){
                    peak=std::max(peak,counts[i]);
                    covered+=counts[i]!=0;
                    mismatch+=float(counts[i])!=peeled[4*i];
                    deep+=std::popcount(counts[n+i])+std::popcount(counts[2*n+i])>=9;
                }
                bool valid=covered>0 && !referenceOverflow_ && mismatch==0;
                if(!publication::save_diagnostic_png(dir/(name+"-overdraw.png"),renderWidth_,renderHeight_,
                    publication::overdraw_rgb(counts,n)))throw std::runtime_error("Cannot export overdraw");
                const auto ref=readTextureRgba(referenceTarget_.color(0),renderWidth_,renderHeight_);
                for(int m:{METHOD_DEPTH_PEEL_REFERENCE,METHOD_WBOIT,METHOD_LAYERED_WBOIT,METHOD_PATTERN_SORTED,METHOD_PATTERN_BINNED}){
                    method_=m;
                    if(m!=METHOD_DEPTH_PEEL_REFERENCE)renderMethod(vp);
                    const std::string tag=m==METHOD_DEPTH_PEEL_REFERENCE?(valid?"reference":"invalid-reference") :
                                            m==METHOD_PATTERN_BINNED?"dbwpdt-k4":METHOD_IDS[m];
                    const auto file=dir/(name+"-"+tag+".png");
                    if(valid && m!=METHOD_DEPTH_PEEL_REFERENCE){
                        const auto image=readTextureRgba(selectedOutputTexture(),renderWidth_,renderHeight_);
                        double sq=0;
                        for(std::size_t i=0;i<n;++i)if(counts[i]){
                            for(int c=0;c<3;c++){
                                double x=double(image[i*4+c])-ref[i*4+c];
                                sq+=x*x;
                            }
                        }
                        if(!std::isfinite(sq))throw std::runtime_error("Nonfinite gallery radiance");
                        quality<<name<<','<<tag<<','<<covered<<','<<peak<<','<<valid<<','<<std::setprecision(10)
                               <<std::sqrt(sq/(3.*covered))<<std::endl;
                        if(!quality)throw std::runtime_error("Cannot save gallery comparison");
                    }
                    displaySelected(renderWidth_,renderHeight_,&photo);
                    glReadBuffer(GL_COLOR_ATTACHMENT0);
                    if(!gfx::research::save_framebuffer_png(file,renderWidth_,renderHeight_))
                        throw std::runtime_error("Cannot write "+file.string());
                    log<<name<<','<<tag<<','<<renderWidth_<<','<<renderHeight_<<','<<alpha_<<','<<lightCount_
                       <<','<<(patternMethod(m)?kernel_:0)<<','<<covered<<','<<peak<<','<<deep<<','<<mismatch
                       <<','<<referenceOverflow_<<','<<valid<<','<<eye.x<<','<<eye.y<<','<<eye.z<<','<<camera_.fov()<<'\n';
                }
                std::cout<<name<<" covered="<<covered<<" max="<<peak<<" unmatched="<<mismatch<<" valid="<<valid<<'\n';
                if(!valid)std::cerr<<"Invalid reference. Exclude from comparisons: "<<name<<'\n';
            }
            if(!log)throw std::runtime_error("Cannot save gallery manifest");
            gfx::research::Framebuffer::bind_default();
            std::cout<<"Gallery: "<<dir.string()<<'\n';
        }
